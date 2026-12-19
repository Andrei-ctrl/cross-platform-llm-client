import re
import unittest
from pathlib import Path


class UiProductionFactoryContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (Path(__file__).resolve().parent / "index.html").read_text(
            encoding="utf-8"
        )

    def _function_body(self, name):
        start = self.html.index(f"function {name}(")
        paren = self.html.index("(", start)
        paren_depth = 0
        cursor = paren
        while cursor < len(self.html):
            if self.html[cursor] == "(":
                paren_depth += 1
            elif self.html[cursor] == ")":
                paren_depth -= 1
                if paren_depth == 0:
                    break
            cursor += 1
        brace = self.html.index("{", cursor)
        depth = 0
        for index in range(brace, len(self.html)):
            char = self.html[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return self.html[start : index + 1]
        self.fail(f"unterminated function {name}")

    def _balanced_from(self, brace, label):
        depth = 0
        for index in range(brace, len(self.html)):
            char = self.html[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return self.html[brace : index + 1]
        self.fail(f"unterminated block {label}")

    def _handler_body(self, anchor):
        start = self.html.index(anchor)
        brace = self.html.index("{", start)
        return self.html[start : brace] + self._balanced_from(brace, anchor)

    def _factory_html(self):
        start = self.html.index('id="view-factory"')
        end = self.html.index('id="view-bench"')
        return self.html[start:end]

    def test_auth_badge_dialog_remember_controls_and_passwordless_viewer_badge(self):
        html = self.html
        topline = html[html.index('<div class="topline">') : html.index("<header")]
        self.assertIn('id="authBadge"', topline)
        self.assertIn('id="authOpen"', topline)
        self.assertIn("SIGN IN", topline)

        dialog_start = html.index('id="authDialog"')
        dialog_end = html.index("</div>\n<script>", dialog_start)
        dialog = html[dialog_start:dialog_end]
        for element_id in (
            "authDialog",
            "authToken",
            "authRemember",
            "authSubmit",
            "authCancel",
            "authError",
        ):
            self.assertIn(f'id="{element_id}"', dialog)
        self.assertIn('role="dialog"', dialog)
        self.assertIn('aria-modal="true"', dialog)
        self.assertIn('type="password"', dialog)
        self.assertIn('type="checkbox"', dialog)

        set_auth = self._function_body("setAuthState")
        self.assertIn("Administrator", set_auth)
        self.assertIn("Viewer", set_auth)
        self.assertIn("Not signed in", set_auth)
        self.assertIn("authState.admin===true", set_auth)
        self.assertIn("authState.viewer===true", set_auth)
        self.assertIn("token_configured", set_auth)

        render_auth = self._function_body("renderAuth")
        self.assertIn("data.auth", render_auth)
        self.assertIn("fetchAuthSession()", render_auth)
        auth_fallback = self._function_body("fetchAuthSession")
        self.assertIn("fetch('/api/auth/session'", auth_fallback)
        self.assertIn("credentials:'same-origin'", auth_fallback)

        # Never force the login dialog on initial /api/state refresh.
        refresh = self._function_body("refresh")
        self.assertIn("renderAuth(data);", refresh)
        self.assertNotIn("openAuthDialog", refresh)

    def test_inline_login_posts_session_and_retries_pending_action_once(self):
        html = self.html
        login = self._handler_body("$('authForm').onsubmit=")
        self.assertIn("ev.preventDefault();", login)
        self.assertIn("fetch('/api/auth/session'", login)
        self.assertIn("method:'POST'", login)
        self.assertIn("credentials:'same-origin'", login)
        self.assertIn("JSON.stringify({token:token,remember:remember})", login)
        self.assertIn("$('authToken')", login)
        self.assertIn("$('authRemember')", login)
        self.assertIn("const errorBox=$('authError')", login)
        self.assertIn("errorBox.textContent=message", login)
        self.assertIn("res.ok", login)
        self.assertIn("setAuthState(nextAuth)", login)
        self.assertIn("const pending=pendingAuthAction", login)
        self.assertIn("pendingAuthAction=null", login)
        self.assertIn("restoreSelection(pending.selection)", login)
        self.assertIn("await runFactoryAction(pending.opts,true)", login)

        post = self._function_body("post")
        self.assertIn("res.status===401||res.status===403", post)
        self.assertIn("adminRequired=data.admin_required===true||data.auth_required===true", post)
        self.assertIn("err.authRequired=authRequired", post)
        self.assertIn("err.data=data", post)
        self.assertIn("data.login_url", post)

        action = self._function_body("runFactoryAction")
        self.assertIn("if(err&&err.authRequired)", action)
        self.assertIn("if(!isRetry&&!opts.authRetried)", action)
        self.assertIn("pendingAuthAction={", action)
        self.assertIn("selection:selection", action)
        self.assertIn("body:body", action)
        self.assertIn("model:body.model!=null?body.model:selection.model", action)
        self.assertIn("mode:body.mode||body.schedule_mode||selection.mode", action)
        self.assertIn("ctx:body.ctx!=null?body.ctx:selection.ctx", action)
        self.assertIn(
            "fingerprint:body.expected_preview_fingerprint!=null?body.expected_preview_fingerprint:(previewState.fingerprint||'')",
            action,
        )
        self.assertIn("openAuthDialog(message)", action)
        self.assertIn("opts.authRetried=true", action)

        restore = self._function_body("restoreSelection")
        self.assertIn("$('model')", restore)
        self.assertIn("$('strategy')", restore)
        self.assertIn("$('ctx')", restore)
        self.assertIn("$('auto')", restore)
        self.assertIn("model.value=value", restore)

        render_deploy = self._function_body("renderDeploy")
        self.assertIn("if(!controlsInitialized)", render_deploy)
        self.assertIn("controlsInitialized=true", render_deploy)

    def test_model_factory_sections_metadata_capacity_preview_and_actions(self):
        factory = self._factory_html()
        for element_id in (
            "modelCard",
            "modelArchitecture",
            "modelQuant",
            "modelFileSize",
            "modelTransformerBlocks",
            "modelPredictionBlocks",
            "modelGgufBlocks",
            "modelContextLength",
            "modelMoe",
            "modelFileStatus",
            "capacityCard",
            "capDiscovered",
            "capRpcEligible",
            "capCandidates",
            "capAllocatable",
            "capWeights",
            "capKv",
            "capComputeBuffers",
            "capSafetyReserve",
            "capDeficit",
            "capStatus",
            "previewCard",
            "placementPreview",
            "placementPreviewBody",
            "placementExcluded",
            "placementWarnings",
            "placementPreviewMeta",
            "modelLayers",
            "plannedLayers",
            "loadedLayers",
            "ctx",
        ):
            self.assertIn(f'id="{element_id}"', factory)
        for label in (
            "CLUSTER CAPACITY",
            "PLACEMENT PREVIEW",
            "MODEL LAYERS",
            "PLANNED LAYERS",
            "LOADED LAYERS",
            "TRANSFORMER BLOCKS",
            "PREDICTION BLOCKS",
            "GGUF BLOCKS",
            "COMPUTE BUFFERS",
            "SAFETY RESERVE",
        ):
            self.assertIn(label, factory)
        self.assertIn('id="optimize"', factory)
        self.assertIn('id="deploy"', factory)
        self.assertNotIn("ALLOCATED LAYERS", self.html.upper())

        render = self._function_body("renderModelFactory")
        for needle in (
            "modelArchitecture",
            "modelQuant",
            "modelFileSize",
            "modelTransformerBlocks",
            "modelPredictionBlocks",
            "modelGgufBlocks",
            "modelContextLength",
            "modelFileStatus",
            "modelLayers",
            "plannedLayers",
            "loadedLayers",
            "Calculating...",
            "capAllocatable",
            "capWeights",
            "capKv",
            "capComputeBuffers",
            "capSafetyReserve",
            "capDeficit",
            "capStatus",
            "placementPreviewBody",
            "placementExcluded",
            "placementWarnings",
            "factoryDeployStage",
            "job.running===true",
            "FAILED",
            "COMPLETED",
        ):
            self.assertIn(needle, render)
        self.assertIn("RPC qualification required", self.html)
        self.assertIn("RPC qualification required", self._function_body("previewDeviceRow"))

        status = self._function_body("modelStatusInfo")
        self.assertIn("AVAILABLE", status)
        self.assertIn("MISSING", status)
        self.assertIn("ERROR", status)
        self.assertIn("metadata_ok===false", status)
        self.assertIn("metadata_error", status)

        loaded = self._function_body("loadedLayersFromRuntime")
        self.assertIn("if(!activePlacementVerified(data)) return null;", loaded)
        self.assertIn("UNVERIFIED", render)
        self.assertIn("Runtime placement verified", render)

    def test_factory_errors_render_in_notice_and_sticky_alert_not_only_log(self):
        notice_body = self._function_body("notice")
        self.assertIn("if(stickyFactoryError&&!opts.force) return;", notice_body)
        show_error = self._function_body("showFactoryError")
        self.assertIn("stickyFactoryError=text", show_error)
        self.assertIn("$('notice')", show_error)
        self.assertIn("$('deploymentError')", show_error)
        self.assertIn("$('deploymentErrorText')", show_error)
        self.assertIn("log(text,'warn')", show_error)
        self.assertIn('id="deploymentError"', self._factory_html())
        self.assertIn('id="dismissDeploymentError"', self._factory_html())
        dismiss = self._handler_body("$('dismissDeploymentError').onclick=")
        self.assertIn("clearFactoryError()", dismiss)

        optimize = self._handler_body("$('optimize').onclick=")
        self.assertIn("clearFactoryError()", optimize)
        self.assertIn("/api/layers/optimize", self.html)
        self.assertIn("url:'/api/layers/optimize'", optimize)
        self.assertIn("ctx:selection.ctx", optimize)
        self.assertIn("auto_distribute:selection.auto", optimize)
        self.assertIn("showFactoryError('Optimize failed: '+message,'warn')", optimize)
        self.assertIn("notice(message,'good',{force:true})", optimize)

        deploy = self._handler_body("$('deploy').onclick=")
        self.assertIn("clearFactoryError()", deploy)
        self.assertIn("expected_preview_fingerprint:previewState.fingerprint||''", deploy)
        self.assertIn("notice(`Deploying ${selection.model}...`,'good',{force:true})", deploy)
        self.assertIn("request_id", deploy)
        self.assertIn("payload.preview_stale===true", deploy)
        self.assertIn("applyPreviewPayload(payload.placement_preview)", deploy)
        self.assertIn("payload.capacity", deploy)
        self.assertIn("Deficit", deploy)
        self.assertIn("showFactoryError('Deploy failed: '+message,'warn')", deploy)

        unload = self._handler_body("$('unload').onclick=")
        self.assertIn("showFactoryError('Unload failed: '+message,'warn')", unload)

        render_deploy = self._function_body("renderDeploy")
        self.assertIn("onclick=async()=>{", render_deploy)
        self.assertIn("/api/models/download", render_deploy)
        self.assertIn("showFactoryError('Model download failed: '+msg,'warn')", render_deploy)

    def test_auto_preview_debounce_sequence_guard_and_stale_deploy_contract(self):
        html = self.html
        self.assertIn("const PREVIEW_DEBOUNCE_MS=150;", html)
        schedule = self._function_body("schedulePreview")
        self.assertIn("const seq=++previewState.seq;", schedule)
        self.assertIn("clearTimeout(previewTimer)", schedule)
        self.assertIn("previewController.abort()", schedule)
        self.assertIn("previewState.loading=true;", schedule)
        self.assertIn("previewState.stale=true;", schedule)
        self.assertIn("previewState.data=null;", schedule)
        self.assertIn("previewState.fingerprint='';", schedule)
        self.assertIn("renderModelFactory(lastState||{})", schedule)
        self.assertIn("delay==null?PREVIEW_DEBOUNCE_MS:delay", schedule)
        self.assertIn("fetchPlacementPreview(seq,sel)", schedule)

        fetch_preview = self._function_body("fetchPlacementPreview")
        self.assertIn("if(seq!==previewState.seq) return;", fetch_preview)
        self.assertIn(
            "if(seq!==previewState.seq||selectionKey(factorySelection())!==key) return;",
            fetch_preview,
        )
        self.assertIn("new AbortController()", fetch_preview)
        self.assertIn("fetch('/api/placement/preview?'+params.toString()", fetch_preview)
        for param in (
            "params.set('model'",
            "params.set('mode'",
            "params.set('ctx'",
            "params.set('auto_distribute'",
        ):
            self.assertIn(param, fetch_preview)
        self.assertIn("previewState.supported=false", fetch_preview)
        self.assertIn("applyPreviewPayload(data)", fetch_preview)
        self.assertIn("showFactoryError('Placement preview failed: '", fetch_preview)

        render_deploy = self._function_body("renderDeploy")
        self.assertIn("if(!previewInitialized&&factorySelection().model)", render_deploy)
        self.assertIn("schedulePreview()", render_deploy)
        self.assertIn("$('model').onchange=()=>{", html)
        self.assertIn("$('strategy').onchange=()=>{", html)
        self.assertIn("$('ctx').onchange=()=>{", html)
        self.assertIn("$('auto').onchange=()=>{", html)
        self.assertIn("schedulePreview();", html)

        ready = self._function_body("previewDeployReady")
        # Contract: deploy is disabled while preview is loading/stale, lacks a
        # fingerprint, or carries plan/capacity failure; only explicit 404
        # legacy fallback (supported===false, stale=false) permits deploy.
        self.assertIn("if(previewState.loading===true||previewState.stale===true) return false;", ready)
        self.assertIn("if(previewState.supported===false) return true;", ready)
        self.assertIn("if(!previewState.fingerprint) return false;", ready)
        self.assertIn("if(data.plan&&data.plan.ok===false) return false;", ready)
        self.assertIn("if(data.capacity&&data.capacity.sufficient===false) return false;", ready)
        sync = self._function_body("syncFactoryButtons")
        self.assertIn("$('deploy').disabled=busy||!deployReady", sync)
        self.assertIn("$('optimize').disabled=busy||previewState.loading===true", sync)
        self.assertIn('id="deploy" class="btn red" disabled', html)

    def test_deployment_history_panel_endpoint_fields_and_render(self):
        factory = self._factory_html()
        for element_id in (
            "deploymentHistoryPanel",
            "deploymentHistory",
            "deploymentHistoryCount",
            "deploymentHistoryTable",
        ):
            self.assertIn(f'id="{element_id}"', factory)
        self.assertIn("DEPLOYMENT HISTORY", factory)
        self.assertIn("/api/deployments/history?limit=50", self.html)

        fetch_history = self._function_body("fetchDeploymentHistory")
        self.assertIn("fetch('/api/deployments/history?limit=50')", fetch_history)
        self.assertIn("Array.isArray(data.deployments)", fetch_history)
        self.assertIn("renderDeploymentHistory(lastState||{},data.deployments)", fetch_history)
        self.assertIn("scheduleDeploymentHistoryPoll()", fetch_history)

        render_history = self._function_body("renderDeploymentHistory")
        for needle in (
            "data.deployment_history",
            "deploymentHistoryCache",
            "rec.finished_at||rec.updated_at||rec.started_at||rec.created_at",
            "rec.model",
            "rec.mode",
            "rec.ctx",
            "rec.status",
            "rec.stage",
            "rec.request_id",
            "verificationText(rec.placement_verification)",
            "rec.error",
            "rec.hint",
        ):
            self.assertIn(needle, render_history)
        self.assertIn("scheduleDeploymentHistoryPoll", self._function_body("refresh"))
        self.assertIn("renderDeploymentHistory(data)", self._function_body("refresh"))
        self.assertIn("fetchDeploymentHistory()", self._function_body("refresh"))
        self.assertIn("},2000)", self._function_body("scheduleDeploymentHistoryPoll"))

    def test_dashboard_script_has_balanced_blocks(self):
        script_start = self.html.index("<script>") + len("<script>")
        script_end = self.html.index("</script>", script_start)
        script = self.html[script_start:script_end]

        def assert_balanced(source):
            stack = []
            pairs = {")": "(", "]": "[", "}": "{"}
            regex_prefix = set("(,=:[!&|?{};")
            prev = ""
            index = 0
            length = len(source)
            while index < length:
                char = source[index]
                nxt = source[index + 1] if index + 1 < length else ""
                if char == "/" and nxt == "/":
                    end = source.find("\n", index)
                    if end == -1:
                        break
                    index = end + 1
                    continue
                if char == "/" and nxt == "*":
                    end = source.find("*/", index + 2)
                    self.assertNotEqual(end, -1, "unterminated block comment")
                    index = end + 2
                    continue
                if char in ("'", '"'):
                    quote = char
                    index += 1
                    while index < length:
                        if source[index] == "\\":
                            index += 2
                            continue
                        if source[index] == quote:
                            index += 1
                            break
                        index += 1
                    else:
                        self.fail("unterminated string literal")
                    prev = "str"
                    continue
                if char == "`":
                    index += 1
                    while index < length:
                        if source[index] == "\\":
                            index += 2
                            continue
                        if source[index] == "`":
                            index += 1
                            break
                        index += 1
                    else:
                        self.fail("unterminated template literal")
                    prev = "str"
                    continue
                if char == "/" and (
                    (prev in regex_prefix)
                    or re.search(r"(return|case|throw|typeof|delete|void|in|of)$", prev or "")
                ):
                    index += 1
                    in_class = False
                    while index < length:
                        current = source[index]
                        if current == "\\":
                            index += 2
                            continue
                        if current == "[":
                            in_class = True
                        elif current == "]":
                            in_class = False
                        elif current == "/" and not in_class:
                            index += 1
                            break
                        elif current == "\n":
                            self.fail("unterminated regex literal")
                        index += 1
                    prev = "regex"
                    continue
                if char in "([{":
                    stack.append(char)
                elif char in ")]}":
                    self.assertTrue(
                        stack and stack[-1] == pairs[char],
                        f"mismatched {char} in dashboard script",
                    )
                    stack.pop()
                if not char.isspace():
                    prev = char
                index += 1
            self.assertEqual(stack, [], "unclosed blocks in dashboard script")

        assert_balanced(script)


if __name__ == "__main__":
    unittest.main()
