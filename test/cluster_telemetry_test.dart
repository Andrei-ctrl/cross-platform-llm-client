import 'package:flutter_test/flutter_test.dart';
import 'package:llama_flutter_android/llama_flutter_android.dart';
import 'package:privatelm/services/cluster_service.dart';

void main() {
  const status = ClusterWorkerStatus(
    state: 'running',
    ramMb: 4300,
    totalRamMb: 7424,
    heldMb: 512,
    bandwidth: 20.5,
    throttled: true,
    cpuCount: 8,
    id: 'worker-1',
  );

  test('telemetry metrics are numeric-only measured values', () {
    final metrics = buildClusterTelemetryMetrics(status: status);
    expect(metrics, {
      'memory_total_mib': 7424,
      'memory_available_mib': 4300,
      'cpu_count': 8,
      'held_mb': 512,
      'throttled': 1,
      'bandwidth_gbps': 20.5,
    });
    for (final value in metrics.values) {
      expect(value, isA<num>());
      expect(value, isNot(isA<bool>()));
      expect(value, isNot(isA<String>()));
    }
  });

  test('unknown memory, cpu and bandwidth values are omitted', () {
    const unknown = ClusterWorkerStatus(state: 'running', heldMb: 0);
    final metrics = buildClusterTelemetryMetrics(status: unknown);
    expect(metrics, {'held_mb': 0, 'throttled': 0});
    expect(metrics.containsKey('memory_total_mib'), isFalse);
    expect(metrics.containsKey('memory_available_mib'), isFalse);
    expect(metrics.containsKey('cpu_count'), isFalse);
    expect(metrics.containsKey('bandwidth_gbps'), isFalse);
  });

  test('measured fallback overrides fill unknown hardware fields', () {
    const unknown = ClusterWorkerStatus(state: 'running', ramMb: 100, heldMb: 5);
    final metrics = buildClusterTelemetryMetrics(
      status: unknown,
      totalRamMb: 2048,
      cpuCount: 4,
    );
    expect(metrics['memory_total_mib'], 2048);
    expect(metrics['memory_available_mib'], 100);
    expect(metrics['cpu_count'], 4);
    expect(metrics['throttled'], 0);
  });

  test('dashboard URL is optional and restricted to http(s)', () {
    expect(normalizeClusterDashboardUrl(null), isNull);
    expect(normalizeClusterDashboardUrl('   '), isNull);
    expect(normalizeClusterDashboardUrl('http://192.168.1.5:8081///'),
        'http://192.168.1.5:8081');
    expect(normalizeClusterDashboardUrl('100.64.0.2:8081'),
        'http://100.64.0.2:8081');
    expect(normalizeClusterDashboardUrl('ftp://example.com:8081'), isNull);
    expect(normalizeClusterDashboardUrl('http://example.com:8081?x=1'),
        isNull);
  });

  test('register payload carries LAN endpoint and optional token', () {
    final payload = buildClusterRegisterPayload(
      deviceId: 'worker-1',
      platform: 'android',
      name: 'Pixel 8',
      endpoint: '192.168.1.17:50052',
      token: ' registration-secret ',
    );
    expect(payload['device_id'], 'worker-1');
    expect(payload['platform'], 'android');
    expect(payload['name'], 'Pixel 8');
    expect(payload['endpoints'], {'lan': '192.168.1.17:50052'});
    expect(payload['rpc_endpoint'], '192.168.1.17:50052');
    expect(payload['registration_token'], 'registration-secret');
    expect((payload['capabilities'] as Map)['target'], isFalse);

    final noToken = buildClusterRegisterPayload(
      deviceId: 'worker-1',
      platform: 'ios',
      name: '',
      endpoint: '192.168.1.17:50052',
    );
    expect(noToken.containsKey('registration_token'), isFalse);
    expect(noToken['name'], 'worker-1');
  });

  test('proc parsers read measured values only', () {
    expect(
      parseClusterMemTotalMb('MemTotal:        7602176 kB\nMemFree: 1 kB\n'),
      7424,
    );
    expect(parseClusterMemTotalMb('MemFree: 1 kB\n'), isNull);
    expect(parseClusterCpuCount('processor\t: 0\nprocessor\t: 1\n'), 2);
    expect(parseClusterCpuCount('model name\t: Phone\n'), isNull);
  });
}
