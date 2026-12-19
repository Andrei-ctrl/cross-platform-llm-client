import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;

import 'package:device_info_plus/device_info_plus.dart';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:get/get.dart';
import 'package:http/http.dart' as http;
import 'package:llama_flutter_android/llama_flutter_android.dart';

import '../core/constants.dart';
import '../core/ui.dart';
import '../platform/io_facade.dart';
import '../platform/wifi_address.dart';
import 'app_log_service.dart';
import 'hive_service.dart';

/// What this phone does in a phone cluster.
enum ClusterRole {
  off,

  /// Runs the model, with part of it on the workers.
  master,

  /// Lends its processor and memory to a master.
  worker,
}

/// One phone's part of the loaded model.
class ClusterShare {
  final String name;
  final double mb;
  final bool isThisPhone;
  const ClusterShare(this.name, this.mb, {this.isThisPhone = false});
}

/// A phone the master can put layers on, for planning a load.
class _Phone {
  final ClusterWorker? worker; // null: the master itself
  final double capacityMb;
  final double speed; // GB/s
  double assignedMb = 0;
  _Phone(this.worker, this.capacityMb, this.speed);
}

/// Normalizes an optional dashboard base URL for the worker registry API.
/// Returns null when telemetry is not configured or the URL is unusable.
/// The dashboard URL is telemetry-only and never becomes an RPC endpoint.
String? normalizeClusterDashboardUrl(String? raw) {
  var text = (raw ?? '').trim();
  if (text.isEmpty) return null;
  if (!text.contains('://')) text = 'http://$text';
  final uri = Uri.tryParse(text);
  if (uri == null ||
      uri.host.isEmpty ||
      (uri.scheme != 'http' && uri.scheme != 'https') ||
      uri.query.isNotEmpty ||
      uri.fragment.isNotEmpty) {
    return null;
  }
  return text.replaceFirst(RegExp(r'/+$'), '');
}

/// Parses a llama.cpp RPC protocol label ("rpc7", "7", "7.0.0") into
/// `[major, minor, patch]`, or null when it is missing/unparseable.
List<int>? parseClusterRpcProtocol(String? raw) {
  var text = (raw ?? '').trim().toLowerCase();
  if (text.startsWith('rpc')) text = text.substring(3).trim();
  if (text.startsWith('v')) text = text.substring(1).trim();
  if (text.isEmpty) return null;
  final parts = text.split('.');
  if (parts.length > 3) return null;
  final numbers = <int>[];
  for (final part in parts) {
    final value = int.tryParse(part);
    if (value == null || value < 0) return null;
    numbers.add(value);
  }
  while (numbers.length < 3) {
    numbers.add(0);
  }
  return numbers;
}

/// Canonical `major.minor.patch` llama.cpp RPC protocol version.
String? normalizeClusterRpcProtocol(String? raw) {
  final parsed = parseClusterRpcProtocol(raw);
  if (parsed == null) return null;
  return '${parsed[0]}.${parsed[1]}.${parsed[2]}';
}

/// Mirrors ggml-rpc's HELLO compatibility check: the coordinator is the
/// client, so the worker (server) major must match and its minor must not be
/// newer than the coordinator's minor. Unparseable versions fail closed.
bool clusterRpcProtocolCompatible(
  String? workerProtocol,
  String? expectedProtocol,
) {
  final worker = parseClusterRpcProtocol(workerProtocol);
  final expected = parseClusterRpcProtocol(expectedProtocol);
  if (worker == null || expected == null) return false;
  return worker[0] == expected[0] && worker[1] <= expected[1];
}

/// Actionable mismatch text used by telemetry logs and qualification reports.
String clusterRpcProtocolMismatchMessage({
  required String workerProtocol,
  required String expectedProtocol,
}) =>
    'RPC protocol mismatch: mobile worker speaks $workerProtocol, coordinator '
    'expects $expectedProtocol. Rebuild/package the Android/iOS worker runtime '
    'with llama.cpp b13501 (RPC $expectedProtocol), then requalify on hardware; '
    'keep this phone candidate-only (target=false) until then.';

/// Parses Android/Linux `/proc/meminfo` `MemTotal` (KiB) into MiB.
/// Returns null when the value is absent or unreadable; never invents memory.
int? parseClusterMemTotalMb(String meminfo) {
  for (final raw in meminfo.split('\n')) {
    final line = raw.trim();
    if (!line.startsWith('MemTotal:')) continue;
    final match = RegExp(r'(\d+)').firstMatch(line);
    final kb = int.tryParse(match?.group(1) ?? '');
    if (kb == null || kb <= 0) return null;
    return kb ~/ 1024;
  }
  return null;
}

/// Counts logical CPUs from Android/Linux `/proc/cpuinfo`.
int? parseClusterCpuCount(String cpuinfo) {
  final pattern = RegExp(r'^processor\s*:');
  final count = cpuinfo
      .split('\n')
      .where((line) => pattern.hasMatch(line.trim()))
      .length;
  return count > 0 ? count : null;
}

/// Numeric-only metrics for `POST /api/v1/workers/{id}/metrics`.
///
/// Unknown total/available memory, CPU count or bandwidth are omitted rather
/// than estimated. Booleans are encoded as 0/1 because the registry rejects
/// strings, booleans, negatives, nulls and non-finite numbers.
Map<String, num> buildClusterTelemetryMetrics({
  required ClusterWorkerStatus status,
  int? totalRamMb,
  int? cpuCount,
}) {
  final metrics = <String, num>{};
  final total =
      totalRamMb != null && totalRamMb > 0 ? totalRamMb : status.totalRamMb;
  if (total > 0) metrics['memory_total_mib'] = total;
  if (status.ramMb > 0) metrics['memory_available_mib'] = status.ramMb;
  final cpus = cpuCount != null && cpuCount > 0 ? cpuCount : status.cpuCount;
  if (cpus > 0) metrics['cpu_count'] = cpus;
  metrics['held_mb'] = status.heldMb < 0 ? 0 : status.heldMb;
  metrics['throttled'] = status.throttled ? 1 : 0;
  if (status.bandwidth.isFinite && status.bandwidth > 0) {
    metrics['bandwidth_gbps'] = status.bandwidth;
  }
  return metrics;
}

/// Body for `POST /api/v1/workers/register`.
///
/// The phone registers its LAN RPC endpoint as telemetry identity only; the
/// configured dashboard URL (LAN or Tailscale) is used for the HTTP call and
/// does not alter inference/RPC placement.
Map<String, dynamic> buildClusterRegisterPayload({
  required String deviceId,
  required String platform,
  required String name,
  required String endpoint,
  String? token,
  String? workerProtocol,
  String? expectedProtocol,
}) {
  final trimmedName = name.trim();
  final rawWorkerProtocol = (workerProtocol ?? '').trim().isEmpty
      ? AppConstants.clusterPackagedWorkerRpcProtocol
      : workerProtocol!.trim();
  final actualProtocol =
      normalizeClusterRpcProtocol(rawWorkerProtocol) ?? rawWorkerProtocol;
  final rawExpectedProtocol = (expectedProtocol ?? '').trim().isEmpty
      ? AppConstants.clusterExpectedRpcProtocol
      : expectedProtocol!.trim();
  final requiredProtocol =
      normalizeClusterRpcProtocol(rawExpectedProtocol) ?? rawExpectedProtocol;
  final compatible =
      clusterRpcProtocolCompatible(actualProtocol, requiredProtocol);
  final payload = <String, dynamic>{
    'device_id': deviceId,
    'platform': platform,
    'name': trimmedName.isEmpty ? deviceId : trimmedName,
    'endpoints': <String, dynamic>{'lan': endpoint},
    'rpc_endpoint': endpoint,
    'rpc_protocol': actualProtocol,
    'worker_protocol_version': actualProtocol,
    'expected_rpc_protocol': requiredProtocol,
    'target_deployable': compatible,
    'capabilities': <String, dynamic>{
      // Do not claim generic RPC/target capability from endpoint reachability:
      // `rpc` reflects actual wire-protocol compatibility, and target stays
      // opt-in false while phones are candidates pending rebuild/qualification.
      'rpc': compatible,
      'rpc_compatible': compatible,
      'rpc_protocol': actualProtocol,
      'worker_protocol_version': actualProtocol,
      'expected_rpc_protocol': requiredProtocol,
      'protocol_match': compatible,
      'target': false,
      'target_deployable': compatible,
      'qualified': false,
      'draft': false,
      'mobile': true,
      'platform': platform,
      'agent_version': '1',
      'qualification_state': compatible
          ? 'protocol_match_pending_hardware_qualification'
          : 'protocol_mismatch_requires_runtime_rebuild',
    },
  };
  final trimmedToken = token?.trim() ?? '';
  if (trimmedToken.isNotEmpty) {
    payload['registration_token'] = trimmedToken;
  }
  return payload;
}

/// Error returned by the dashboard worker registry API.
class ClusterTelemetryHttpException implements Exception {
  final int statusCode;
  final String message;
  const ClusterTelemetryHttpException(this.statusCode, this.message);

  @override
  String toString() => 'ClusterTelemetryHttpException($statusCode): $message';
}

/// Small HTTP client for the dashboard worker registry API.
class ClusterWorkerTelemetryClient {
  ClusterWorkerTelemetryClient({
    required this.baseUrl,
    http.Client? client,
    this.timeout = const Duration(seconds: 5),
  }) : _client = client ?? http.Client();

  final String baseUrl;
  final Duration timeout;
  final http.Client _client;
  bool _closed = false;

  Future<Map<String, dynamic>> _post(
      String path, Map<String, dynamic> payload) async {
    final response = await _client
        .post(
          Uri.parse('$baseUrl$path'),
          headers: const {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
          },
          body: jsonEncode(payload),
        )
        .timeout(timeout);
    Map<String, dynamic>? decoded;
    if (response.body.isNotEmpty) {
      try {
        final value = jsonDecode(response.body);
        if (value is Map) decoded = value.cast<String, dynamic>();
      } catch (_) {
        // Non-JSON error pages are handled by the status check below.
      }
    }
    if (response.statusCode < 200 || response.statusCode >= 300) {
      throw ClusterTelemetryHttpException(
        response.statusCode,
        decoded?['error']?.toString() ?? 'HTTP ${response.statusCode}',
      );
    }
    return decoded ?? const <String, dynamic>{};
  }

  Future<String?> register(Map<String, dynamic> payload) async {
    final result = await _post('/api/v1/workers/register', payload);
    final token = result['registration_token'];
    return token is String && token.isNotEmpty ? token : null;
  }

  Future<void> heartbeat({
    required String deviceId,
    required String token,
    String state = 'ready',
  }) =>
      _post('/api/v1/workers/${Uri.encodeComponent(deviceId)}/heartbeat', {
        'registration_token': token,
        'state': state,
      });

  Future<void> sendMetrics({
    required String deviceId,
    required String token,
    required Map<String, num> metrics,
  }) =>
      _post('/api/v1/workers/${Uri.encodeComponent(deviceId)}/metrics', {
        'registration_token': token,
        'metrics': metrics,
      });

  Future<void> unregister({
    required String deviceId,
    required String token,
  }) =>
      _post('/api/v1/workers/${Uri.encodeComponent(deviceId)}/unregister', {
        'registration_token': token,
      });

  void close() {
    if (_closed) return;
    _closed = true;
    _client.close();
  }
}

/// Phone cluster: spread a GGUF model across phones on the same Wi-Fi.
/// The master runs the model; workers hold part of its layers.
class ClusterService extends GetxService {
  final HiveService _hive = Get.find<HiveService>();

  static bool get isSupported => !kIsWeb && (Platform.isAndroid || Platform.isIOS);

  /// Running a model across workers is Android-only for now; iOS devices
  /// can be workers (their GPU serves a master's layers).
  static bool get canBeMaster => !kIsWeb && Platform.isAndroid;

  /// iOS can't stop the worker without closing the app.
  static bool get workerStopsWithApp => !kIsWeb && Platform.isIOS;

  /// QR codes a worker shows: privatelm://worker?host=…&port=…
  static const _qrScheme = 'privatelm';

  /// Speed assumed for workers paired before they reported one (GB/s).
  static const _unknownSpeed = 4.0;

  /// Workers the master can use on its next GGUF load.
  final workers = <ClusterWorker>[].obs;

  /// Master mode: use [workers] when loading GGUF models.
  final enabled = false.obs;

  final found = <ClusterWorker>[].obs;
  final isScanning = false.obs;

  /// This phone's worker service.
  final worker = const ClusterWorkerStatus(state: 'stopped').obs;
  final _workerRequested = false.obs;

  /// The API server is running (other devices, e.g. a PC, use the model).
  final serving = false.obs;

  /// This phone's Wi-Fi address, or null when it isn't on Wi-Fi.
  final wifiAddress = RxnString();

  /// How the loaded model is spread across phones; empty when it isn't.
  final split = <ClusterShare>[].obs;

  String deviceName = '';
  double? _localSpeed;
  Timer? _statusTimer;

  /// Worker registry telemetry heartbeat/metrics interval. Must stay well
  /// below the dashboard's 30 s stale heartbeat TTL.
  static const Duration telemetryInterval = Duration(seconds: 10);
  static const Duration _telemetryTimeout = Duration(seconds: 5);

  Timer? _telemetryTimer;
  ClusterWorkerTelemetryClient? _telemetryClient;
  String? _telemetryBaseUrl;
  String? _telemetryToken;
  String? _telemetryDeviceId;
  bool _telemetryRegistered = false;
  bool _telemetryBusy = false;
  int _telemetryGeneration = 0;
  String? _lastTelemetryError;

  int? _fallbackTotalRamMb;
  int? _fallbackCpuCount;
  bool _fallbackHardwareLoaded = false;

  ClusterRole get role => _workerRequested.value || worker.value.running
      ? ClusterRole.worker
      : enabled.value
          ? ClusterRole.master
          : ClusterRole.off;

  /// "Pixel 8 72% · POCO F1 28%", or null when the model isn't split.
  String? get splitSummary {
    final total = split.fold<double>(0, (a, s) => a + s.mb);
    if (split.length < 2 || total <= 0) return null;
    return split.map((s) => '${s.name} ${(s.mb / total * 100).round()}%').join(' · ');
  }

  @override
  void onInit() {
    super.onInit();
    enabled.value = _hive.getSetting<bool>(AppConstants.keyClusterEnabled) ?? false;
    final saved = _hive.getSetting<List>(AppConstants.keyClusterWorkers) ?? const [];
    workers.assignAll(saved.whereType<Map>().map(ClusterWorker.fromMap));
    if (isSupported) {
      if (Platform.isIOS) {
        DeviceInfoPlugin().iosInfo.then((info) => deviceName = info.modelName);
      } else {
        DeviceInfoPlugin().androidInfo.then((info) => deviceName = info.model);
      }
      refreshWorkerStatus().then((_) {
        if (worker.value.running) _watchWorker();
      });
      // A worker runs at full speed only while PrivateLM is on screen (it
      // borrows the app's priority), so keep the screen on while sharing.
      ever<ClusterWorkerStatus>(worker, (_) => _updateKeepScreenOn());
      ever<bool>(serving, (_) => _updateKeepScreenOn());
      refreshWifiAddress();
    }
  }

  @override
  void onClose() {
    _statusTimer?.cancel();
    _statusTimer = null;
    _telemetryTimer?.cancel();
    _telemetryTimer = null;
    unawaited(_stopWorkerTelemetry());
    super.onClose();
  }

  /// Android throttles a phone whose screen is off (slow cores, low CPU
  /// share), so keep it on while this device works for others: as a worker,
  /// or serving the model over the network.
  bool? _screenKeptOn;
  void _updateKeepScreenOn() {
    final s = worker.value;
    final on = s.running || s.starting || serving.value;
    if (on == _screenKeptOn) return;
    _screenKeptOn = on;
    LlamaCluster.setKeepScreenOn(on).catchError((_) {});
  }

  Future<void> setRole(ClusterRole next) async {
    if (next == role) return;
    if (next != ClusterRole.worker && role == ClusterRole.worker) {
      if (workerStopsWithApp) {
        showToast('Still sharing', 'Close PrivateLM to stop sharing this device.');
        return;
      }
      await stopWorker();
    }
    await _setEnabled(next == ClusterRole.master);
    if (next == ClusterRole.worker) await startWorker();
    await refreshWifiAddress();
  }

  // ── Worker ─────────────────────────────────────────────────────────────

  /// What the master scans to add this phone, once the worker is running.
  String? get workerQrData {
    final host = wifiAddress.value;
    final status = worker.value;
    if (host == null || !status.running) return null;
    return Uri(scheme: _qrScheme, host: 'worker', queryParameters: {
      'host': host,
      'port': '${LlamaCluster.defaultPort}',
      if (deviceName.isNotEmpty) 'name': deviceName,
      if (status.ramMb > 0) 'ram': '${status.ramMb}',
      if (status.bandwidth > 0) 'bw': status.bandwidth.toStringAsFixed(1),
      if (status.id != null) 'id': status.id!,
    }).toString();
  }

  Future<void> startWorker() async {
    if (Platform.isAndroid) {
      // Unrestricted battery keeps Android (Samsung especially) from moving
      // the worker to slow cores once it gets busy.
      final status = await LlamaCluster.workerStatus();
      if (!status.batteryUnrestricted) await LlamaCluster.requestBatteryUnrestricted();
    }
    _workerRequested.value = true;
    worker.value = const ClusterWorkerStatus(state: 'starting');
    await LlamaCluster.startWorker();
    _watchWorker();
  }

  Future<void> stopWorker() async {
    _workerRequested.value = false;
    _statusTimer?.cancel();
    _statusTimer = null;
    await _stopWorkerTelemetry();
    await LlamaCluster.stopWorker();
    await Future.delayed(const Duration(milliseconds: 600));
    await refreshWorkerStatus();
  }

  /// Follows the worker service (its own process) while it runs: whether a
  /// master is connected and how much it holds.
  void _watchWorker() {
    _statusTimer?.cancel();
    var checks = 0;
    _statusTimer = Timer.periodic(const Duration(seconds: 2), (_) async {
      await refreshWorkerStatus();
      final s = worker.value;
      if (s.running) {
        checks = 0;
      } else if (!s.starting && ++checks > 3) {
        // Give the service a few seconds to come up before calling it stopped.
        _workerRequested.value = false;
        _statusTimer?.cancel();
        _statusTimer = null;
        await _stopWorkerTelemetry();
      }
    });
  }

  Future<void> refreshWorkerStatus() async {
    try {
      final status =
          await _withMeasuredPlatformStatus(await LlamaCluster.workerStatus());
      worker.value = status;
      if (status.running) {
        _startWorkerTelemetry();
      } else if (!status.starting) {
        unawaited(_stopWorkerTelemetry());
      }
    } catch (e) {
      Get.find<AppLogService>().error('Cluster worker status failed', details: e);
    }
  }

  /// Android's status map currently omits a few measured hardware fields.
  /// Fill total RAM/CPU count from readable OS files instead of guessing, and
  /// cache them because physical RAM and CPU count do not change.
  Future<ClusterWorkerStatus> _withMeasuredPlatformStatus(
      ClusterWorkerStatus status) async {
    var total = status.totalRamMb;
    var cpu = status.cpuCount;
    if ((total <= 0 || cpu <= 0) && Platform.isAndroid) {
      if (!_fallbackHardwareLoaded) {
        _fallbackHardwareLoaded = true;
        _fallbackTotalRamMb = await _readProcMemTotalMb();
        _fallbackCpuCount = await _readProcCpuCount();
      }
      if (total <= 0 && _fallbackTotalRamMb != null) total = _fallbackTotalRamMb!;
      if (cpu <= 0 && _fallbackCpuCount != null) cpu = _fallbackCpuCount!;
    }
    if (total == status.totalRamMb && cpu == status.cpuCount) return status;
    return status.copyWith(
      totalRamMb: total > 0 ? total : null,
      cpuCount: cpu > 0 ? cpu : null,
    );
  }

  static Future<int?> _readProcMemTotalMb() async {
    try {
      final text = utf8.decode(await File('/proc/meminfo').readAsBytes());
      return parseClusterMemTotalMb(text);
    } catch (_) {
      return null;
    }
  }

  static Future<int?> _readProcCpuCount() async {
    try {
      final text = utf8.decode(await File('/proc/cpuinfo').readAsBytes());
      return parseClusterCpuCount(text);
    } catch (_) {
      return null;
    }
  }

  // ── Worker telemetry (dashboard worker registry) ───────────────────────
  //
  // Optional opt-in reporting to `/api/v1/workers/*`: when
  // `keyClusterDashboardUrl` is configured and this phone is a running
  // worker, every 10 s it registers with the LAN RPC endpoint as identity,
  // sends a heartbeat (`state: ready`) and numerically measured metrics
  // (`memory_total_mib`, `memory_available_mib`, `cpu_count`, `held_mb`,
  // `throttled` 0/1, optional `bandwidth_gbps`). Unknown values are omitted.
  // The configured dashboard URL may be a LAN or Tailscale URL and is used
  // only for telemetry, never for RPC placement. Registration tokens come
  // from `keyClusterDashboardToken` (preconfigured) or from the register
  // response and are persisted there for later calls. All network errors are
  // caught/logged and never disrupt the worker. Stopping the worker or
  // closing the app sends a best-effort unregister.

  ({String url, String? token})? _telemetryConfig() {
    try {
      final url = normalizeClusterDashboardUrl(
          _hive.getSetting<String>(AppConstants.keyClusterDashboardUrl));
      if (url == null) return null;
      final rawToken = _hive
          .getSetting<String>(AppConstants.keyClusterDashboardToken)
          ?.trim();
      return (
        url: url,
        token: rawToken == null || rawToken.isEmpty ? null : rawToken,
      );
    } catch (_) {
      return null;
    }
  }

  void _startWorkerTelemetry() {
    if (_telemetryTimer != null) return;
    if (_telemetryConfig() == null) return;
    final status = worker.value;
    final id = status.id;
    if (!status.running || id == null || id.isEmpty) return;
    final generation = ++_telemetryGeneration;
    _telemetryTimer = Timer.periodic(telemetryInterval, (_) {
      if (generation == _telemetryGeneration) {
        unawaited(_runTelemetryTick(generation));
      }
    });
    unawaited(_runTelemetryTick(generation));
  }

  Future<void> _runTelemetryTick(int generation) async {
    if (_telemetryBusy || generation != _telemetryGeneration) return;
    final status = worker.value;
    if (!status.running) return;
    final deviceId = status.id;
    if (deviceId == null || deviceId.isEmpty) return;
    final config = _telemetryConfig();
    if (config == null) return;

    _telemetryBusy = true;
    try {
      if (_telemetryBaseUrl != config.url) {
        _telemetryClient?.close();
        _telemetryClient = null;
        _telemetryBaseUrl = config.url;
        _telemetryRegistered = false;
        _telemetryDeviceId = null;
        _telemetryToken = config.token;
      }
      if (_telemetryDeviceId != deviceId) {
        _telemetryDeviceId = deviceId;
        _telemetryRegistered = false;
      }
      if (_telemetryToken == null && config.token != null) {
        _telemetryToken = config.token;
      }
      final client = _telemetryClient ??
          ClusterWorkerTelemetryClient(
            baseUrl: config.url,
            timeout: _telemetryTimeout,
          );
      _telemetryClient ??= client;
      if (!_telemetryRegistered) {
        final host = wifiAddress.value ?? await localWifiAddress();
        if (host == null || host.isEmpty) return;
        if (generation != _telemetryGeneration) return;
        final endpoint = '$host:${LlamaCluster.defaultPort}';
        final payload = buildClusterRegisterPayload(
          deviceId: deviceId,
          platform: Platform.isIOS ? 'ios' : 'android',
          name: deviceName,
          endpoint: endpoint,
          token: _telemetryToken,
          workerProtocol: status.rpcProtocol,
        );
        final issued = await client.register(payload);
        if (generation != _telemetryGeneration) return;
        if (issued != null && issued.isNotEmpty) {
          _telemetryToken = issued;
          if (issued != config.token) {
            try {
              await _hive.setSetting(
                  AppConstants.keyClusterDashboardToken, issued);
            } catch (_) {
              // Keep the in-memory token for this session.
            }
          }
        }
        if (_telemetryToken == null || _telemetryToken!.isEmpty) {
          _noteTelemetryFailure('dashboard did not issue a registration token');
          return;
        }
        _telemetryRegistered = true;
        _lastTelemetryError = null;
        final reportedProtocol = normalizeClusterRpcProtocol(
                status.rpcProtocol.isEmpty
                    ? AppConstants.clusterPackagedWorkerRpcProtocol
                    : status.rpcProtocol) ??
            AppConstants.clusterPackagedWorkerRpcProtocol;
        final protocolCompatible = clusterRpcProtocolCompatible(
          reportedProtocol,
          AppConstants.clusterExpectedRpcProtocol,
        );
        _logTelemetryInfo(
          protocolCompatible
              ? 'Phone cluster telemetry registered with dashboard '
                  '(RPC $reportedProtocol)'
              : clusterRpcProtocolMismatchMessage(
                  workerProtocol: reportedProtocol,
                  expectedProtocol: AppConstants.clusterExpectedRpcProtocol,
                ),
        );
      }
      final token = _telemetryToken;
      if (token == null || token.isEmpty) return;
      await client.heartbeat(deviceId: deviceId, token: token, state: 'ready');
      if (generation != _telemetryGeneration) return;
      final metrics = buildClusterTelemetryMetrics(status: status);
      await client.sendMetrics(
        deviceId: deviceId,
        token: token,
        metrics: metrics,
      );
      if (generation != _telemetryGeneration) return;
      _lastTelemetryError = null;
    } on ClusterTelemetryHttpException catch (e) {
      if (generation == _telemetryGeneration) {
        if (e.statusCode == 404) _telemetryRegistered = false;
        _noteTelemetryFailure('dashboard worker API returned ${e.statusCode}');
      }
    } catch (e) {
      if (generation == _telemetryGeneration) {
        _noteTelemetryFailure('dashboard telemetry failed: $e');
      }
    } finally {
      if (generation == _telemetryGeneration) _telemetryBusy = false;
    }
  }

  Future<void> _stopWorkerTelemetry() async {
    final timer = _telemetryTimer;
    if (timer == null && _telemetryClient == null) return;
    _telemetryTimer = null;
    timer?.cancel();
    _telemetryGeneration++;
    final client = _telemetryClient;
    _telemetryClient = null;
    final registered = _telemetryRegistered;
    final deviceId = _telemetryDeviceId;
    final token = _telemetryToken;
    _telemetryRegistered = false;
    _telemetryDeviceId = null;
    _telemetryBusy = false;
    if (client == null) return;
    if (registered && deviceId != null && token != null && token.isNotEmpty) {
      try {
        await client.unregister(deviceId: deviceId, token: token);
      } catch (e) {
        _noteTelemetryFailure('dashboard unregister failed: $e');
      }
    }
    client.close();
  }

  void _noteTelemetryFailure(String message) {
    if (_lastTelemetryError == message) return;
    _lastTelemetryError = message;
    if (Get.isRegistered<AppLogService>()) {
      Get.find<AppLogService>().warning('Phone cluster telemetry: $message');
    }
  }

  void _logTelemetryInfo(String message) {
    if (Get.isRegistered<AppLogService>()) {
      Get.find<AppLogService>().info(message);
    }
  }

  /// Finds this device's IPv4 address on Wi-Fi (wlan* on Android, en0 on
  /// iOS), if any.
  Future<void> refreshWifiAddress() async {
    try {
      wifiAddress.value = await localWifiAddress();
    } catch (_) {
      wifiAddress.value = null;
    }
  }

  // ── Master: workers ────────────────────────────────────────────────────

  /// Adds the worker from a scanned QR code. Returns an error message, or
  /// null on success.
  Future<String?> addFromQr(String data) async {
    final uri = Uri.tryParse(data.trim());
    final params = uri?.queryParameters ?? const {};
    final host = params['host'];
    final port = int.tryParse(params['port'] ?? '');
    if (uri == null || uri.scheme != _qrScheme || host == null || port == null) {
      return 'That isn\'t a PrivateLM worker code';
    }
    return _add(ClusterWorker(
      name: params['name'] ?? host,
      host: host,
      port: port,
      ramMb: int.tryParse(params['ram'] ?? ''),
      bandwidth: double.tryParse(params['bw'] ?? ''),
      model: params['name'],
      id: params['id'],
    ));
  }

  /// Adds a worker by IP ("192.168.1.20" or "192.168.1.20:50052"). Returns
  /// an error message, or null on success.
  Future<String?> addManual(String input) async {
    final text = input.trim();
    if (text.isEmpty) return 'Enter the worker phone\'s IP address';
    final host = text.contains(':') ? text.substring(0, text.lastIndexOf(':')) : text;
    final port = text.contains(':')
        ? int.tryParse(text.substring(text.lastIndexOf(':') + 1))
        : LlamaCluster.defaultPort;
    if (host.isEmpty || port == null) return 'Use the form 192.168.1.20:50052';
    return _add(ClusterWorker(name: host, host: host, port: port));
  }

  Future<String?> addFound(ClusterWorker w) => _add(w);

  /// Finds saved workers that no longer answer at their address (they moved
  /// to another Wi-Fi, a hotspot, or got a new IP) by their device ID on
  /// the network, and updates them. Returns the ones still unreachable.
  Future<List<ClusterWorker>> relocateWorkers() async {
    final missing = <ClusterWorker>[];
    for (final w in workers) {
      if (!await LlamaCluster.probe(w.endpoint)) missing.add(w);
    }
    if (missing.isEmpty) return const [];
    final seen = await LlamaCluster.discover();
    var moved = 0;
    final unreachable = <ClusterWorker>[];
    for (final w in missing) {
      final match = seen.firstWhereOrNull((s) => w.id != null && s.id == w.id);
      final i = workers.indexWhere((x) => x.endpoint == w.endpoint);
      if (match == null || match.endpoint == w.endpoint || i < 0) {
        unreachable.add(w);
        continue;
      }
      workers[i] = w.movedTo(match.host, match.port);
      moved++;
    }
    if (moved > 0) {
      await _save();
      Get.find<AppLogService>().info('Phone cluster: found $moved worker(s) at a new address');
    }
    return unreachable;
  }

  Future<String?> _add(ClusterWorker worker) async {
    if (!await LlamaCluster.probe(worker.endpoint)) {
      return 'Can\'t reach ${worker.endpoint}. Check that the phone is a worker '
          'and on the same Wi-Fi.';
    }
    workers.removeWhere((w) => w.endpoint == worker.endpoint);
    workers.add(worker);
    found.removeWhere((w) => w.endpoint == worker.endpoint);
    await _save();
    return null;
  }

  Future<void> remove(ClusterWorker w) async {
    workers.removeWhere((s) => s.endpoint == w.endpoint);
    await _save();
  }

  bool isAdded(ClusterWorker w) => workers.any((s) => s.endpoint == w.endpoint);

  /// Looks for workers on the Wi-Fi (doesn't work on every router).
  Future<void> scanNearby() async {
    if (isScanning.value) return;
    isScanning.value = true;
    try {
      final list = await LlamaCluster.discover();
      found.assignAll(list.where((w) => !isAdded(w)));
    } finally {
      isScanning.value = false;
    }
  }

  Future<void> _setEnabled(bool value) async {
    enabled.value = value;
    await _hive.setSetting(AppConstants.keyClusterEnabled, value);
  }

  Future<void> _save() => _hive.setSetting(
      AppConstants.keyClusterWorkers, [for (final w in workers) w.toMap()]);

  // ── Master: loading ────────────────────────────────────────────────────

  /// Plans a GGUF load right before it starts and hands the plan to the
  /// native engine (or turns cluster mode off for it). Returns the number of
  /// workers used; throws with a readable message if the model won't fit
  /// or a worker can't be reached.
  ///
  /// If the model fits on this phone, asks whether to keep it here (faster:
  /// no Wi-Fi in the loop) or share it with the workers anyway. Otherwise
  /// the fastest phones are filled first, up to their free memory: phones
  /// take turns on every token, so the most work belongs on the fastest one,
  /// and phones that aren't needed are left out (one less Wi-Fi hop each).
  Future<int> applyForNextLoad(String modelPath, {String? modelName}) async {
    split.clear();
    if (!isSupported) return 0;
    if (!enabled.value || workers.isEmpty) {
      await LlamaCluster.clear();
      return 0;
    }

    // Workers that are off or away are left out, not fatal: the model may
    // fit without them.
    final offline = await relocateWorkers();
    final available = workers.where((w) => !offline.any((o) => o.endpoint == w.endpoint)).toList();
    if (offline.isNotEmpty) {
      final names = offline.map((w) => w.model ?? w.name).join(', ');
      showToast('Phone cluster', 'Not reachable, loading without: $names');
    }

    final modelMb = await File(modelPath).length() / (1024 * 1024);
    final needMb = modelMb * 1.1; // + KV cache and working buffers
    _localSpeed ??= await LlamaCluster.benchmark();
    // Free RAM: workers report theirs when they start. The master also runs
    // the app and the KV cache, so it offers less of its own.
    final master = _Phone(null, await LlamaCluster.localFreeRamMb() * 0.7, _localSpeed!);
    final phones = [
      master,
      for (final w in available)
        _Phone(w, (w.ramMb ?? 2000) * 0.75, w.bandwidth ?? _unknownSpeed),
    ];
    final totalMb = phones.fold<double>(0, (a, p) => a + p.capacityMb);
    if (needMb > totalMb) {
      throw Exception('This model (${_gb(modelMb)}) is too big for these '
          '${phones.length} phones: together they have about ${_gb(totalMb)} '
          'free.${offline.isEmpty ? '' : ' Not reachable: ${offline.map((w) => w.model ?? w.name).join(', ')}.'} '
          'Add another worker, close apps on the phones, or pick a '
          'smaller model.');
    }

    if (available.isEmpty) {
      await LlamaCluster.clear();
      return 0;
    }
    if (needMb <= master.capacityMb) {
      final share = await _askFitsHere(
          modelName ?? modelPath.split('/').last, modelMb, available.length);
      if (!share) {
        await LlamaCluster.clear();
        return 0;
      }
      _splitBySpeed(phones, needMb);
    } else {
      _fillFastestFirst(phones, needMb);
    }

    final used = phones.where((p) => p.worker != null && p.assignedMb > 0).toList();
    if (used.isEmpty) {
      await LlamaCluster.clear();
      return 0;
    }
    try {
      await LlamaCluster.setCluster(
        [for (final p in used) p.worker!],
        weights: [for (final p in used) p.assignedMb],
        localWeight: master.assignedMb,
      );
    } on PlatformException catch (e) {
      throw Exception(
          '${e.message ?? 'A worker is unreachable'}. Turn on Worker on that '
          'phone, or set this phone\'s Phone cluster to Off.');
    }
    return used.length;
  }

  /// Fastest first, each up to its free memory, until the model is placed.
  static void _fillFastestFirst(List<_Phone> phones, double needMb) {
    final bySpeed = [...phones]..sort((a, b) => b.speed.compareTo(a.speed));
    var left = needMb;
    for (final p in bySpeed) {
      p.assignedMb = math.min(p.capacityMb, left);
      left -= p.assignedMb;
    }
  }

  /// Shares in proportion to speed, capped at each phone's free memory
  /// (what a capped phone can't take goes to the others).
  static void _splitBySpeed(List<_Phone> phones, double needMb) {
    var open = [...phones];
    var left = needMb;
    while (open.isNotEmpty && left > 0.5) {
      final speedSum = open.fold<double>(0, (a, p) => a + p.speed);
      final capped = [
        for (final p in open)
          if (p.assignedMb + left * p.speed / speedSum >= p.capacityMb) p,
      ];
      if (capped.isEmpty) {
        for (final p in open) {
          p.assignedMb += left * p.speed / speedSum;
        }
        left = 0;
      } else {
        for (final p in capped) {
          left -= p.capacityMb - p.assignedMb;
          p.assignedMb = p.capacityMb;
        }
        open = open.where((p) => !capped.contains(p)).toList();
      }
    }
  }

  /// LiteRT models can't be split across phones (the cluster is llama.cpp).
  /// When this phone is a master with workers, asks before loading one here
  /// alone. True to go ahead.
  Future<bool> confirmLiteRtRunsHere(String model) async {
    final context = Get.context;
    if (role != ClusterRole.master || workers.isEmpty || context == null) return true;
    final go = await showAppSheet<bool>(
      context,
      title: 'This model can\'t use your workers',
      subtitle: '${model.replaceAll(RegExp(r'\.(litertlm|task)$'), '')} is a LiteRT '
          'model, and only GGUF models can be shared across phones. It will run '
          'on this phone only. To use your workers, load a GGUF model instead.',
      builder: (ctx) => Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          PrimaryButton(
            label: 'Load on this phone only',
            icon: Icons.smartphone_rounded,
            onPressed: () => Navigator.pop(ctx, true),
          ),
          const SizedBox(height: 10),
          TonalButton.neutral(ctx, label: 'Cancel', onTap: () => Navigator.pop(ctx, false)),
        ],
      ),
    );
    return go == true;
  }

  /// "Fits on this phone" sheet. True to share with workers anyway.
  Future<bool> _askFitsHere(String model, double modelMb, int workerCount) async {
    final context = Get.context;
    if (context == null) return false;
    final share = await showAppSheet<bool>(
      context,
      title: 'This model fits on this phone',
      subtitle: '${model.replaceAll(RegExp(r'\.gguf$'), '')} needs about '
          '${_gb(modelMb)}, and this phone has room for it. Running it here '
          'is faster, because sharing sends every word over Wi-Fi. Share it '
          'to free up memory on this phone.',
      builder: (ctx) => Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          PrimaryButton(
            label: 'Load on this phone only',
            icon: Icons.smartphone_rounded,
            onPressed: () => Navigator.pop(ctx, false),
          ),
          const SizedBox(height: 10),
          TonalButton.neutral(
            ctx,
            label: 'Share with $workerCount worker${workerCount == 1 ? '' : 's'}',
            onTap: () => Navigator.pop(ctx, true),
          ),
        ],
      ),
    );
    return share == true;
  }

  /// Reads where the model actually went after a cluster load. Workers'
  /// shares come from llama.cpp's per-device weight buffers; this phone's
  /// share is the rest of the file, because its own buffers overlap (the
  /// mapped file and the CPU's repacked copy of the same weights).
  Future<void> refreshSplit(String modelPath) async {
    final buffers = await LlamaCluster.lastLoadBuffers();
    final remote = <String, double>{};
    for (final b in buffers) {
      final open = b.name.indexOf('[');
      if (open < 0) continue;
      final endpoint = b.name.substring(open + 1, b.name.lastIndexOf(']'));
      final name = workers.firstWhereOrNull((w) => w.endpoint == endpoint)?.model ?? endpoint;
      remote[name] = (remote[name] ?? 0) + b.mb;
    }
    final fileMb = await File(modelPath).length() / (1024 * 1024);
    final remoteMb = remote.values.fold<double>(0, (a, b) => a + b);
    split.assignAll([
      ClusterShare(deviceName.isEmpty ? 'This phone' : deviceName,
          math.max(0, fileMb - remoteMb), isThisPhone: true),
      for (final e in remote.entries) ClusterShare(e.key, e.value),
    ]);
  }

  void clearSplit() => split.clear();

  static String _gb(double mb) => '${(mb / 1024).toStringAsFixed(1)} GB';
}
