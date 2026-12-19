import unittest
from pathlib import Path


class UiRoleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (Path(__file__).resolve().parent / "index.html").read_text(
            encoding="utf-8"
        )

    def _function_body(self, name):
        start = self.html.index(f"function {name}(")
        brace = self.html.index("{", start)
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

    def test_find_watch_uses_exact_endpoint_or_name_without_fuzzy_fallback(self):
        find_watch = self._function_body("findWatch")
        find_row = self._function_body("findMachineRow")
        self.assertIn("findMachineRow(", find_watch)
        self.assertNotIn(".includes(", find_watch)
        self.assertNotIn("String(w.name||'').toLowerCase().includes", self.html)
        self.assertNotIn("String(w.endpoint||'').includes", self.html)
        self.assertNotIn("name.includes(", self.html)
        self.assertIn("normEndpoint(row.endpoint)", find_row)
        self.assertIn("endpointHost(ep)", find_row)
        self.assertIn("rowName===name", find_row)
        self.assertIn("return null;", find_row)

    def test_serving_requires_running_verified_active_placement(self):
        verified = self._function_body("activePlacementVerified")
        serving = self._function_body("servingEndpoints")
        role = self._function_body("roleForMachine")

        self.assertIn("if(!llama.running) return false;", verified)
        self.assertIn("if(verification==='runtime_mismatch') return false;", verified)
        self.assertIn("if(llama.placement_match===false) return false;", verified)
        self.assertIn("return verification==='runtime_verified';", verified)
        self.assertIn("if(!activePlacementVerified(data)) return eps;", serving)
        self.assertIn("if(llama.running&&(activeByWatch||activeByLadder))", role)
        self.assertNotIn("share!=null", role)
        self.assertNotIn("layer_predicted", role)
        self.assertNotIn("state==='COMPUTING'||namedHit", role)

    def test_serving_endpoints_prefer_observed_placement_devices(self):
        serving = self._function_body("servingEndpoints")
        rows = self._function_body("placementDeviceRows")

        self.assertIn("llama.actual_allocation&&llama.actual_allocation.devices", serving)
        self.assertIn("llama.actual&&llama.actual.devices", serving)
        self.assertIn("modelInfo.actual_placement&&modelInfo.actual_placement.device_ids", serving)
        self.assertIn("actualIds.has(String(d.id).trim())", serving)
        self.assertIn("placement.predicted_devices||placement.devices", serving)
        self.assertIn("membership.endpoints", serving)
        self.assertIn("add(placement.devices);", rows)
        self.assertIn("add(placement.predicted_devices);", rows)
        self.assertIn("add(llama.membership&&llama.membership.devices);", rows)
        self.assertNotIn("schedule_plan", serving)

    def test_role_model_orders_offline_before_serving_and_labels_reserve_roles(self):
        role = self._function_body("roleForMachine")
        offline_index = role.index("if(machineIsOffline(m)) return {label:'OFFLINE',cls:'offline'};")
        serving_index = role.index("return {label:'SERVING',cls:'serving'};")
        candidate_index = role.index("return {label:'CANDIDATE',cls:'discovered'};")
        standby_index = role.index("return {label:'STANDBY',cls:'standby'};")

        self.assertLess(offline_index, serving_index)
        self.assertLess(serving_index, candidate_index)
        self.assertLess(candidate_index, standby_index)
        self.assertIn("if(m.mobile){", role)
        self.assertIn("if(m.worker!=='up') return {label:'RPC UNAVAILABLE',cls:'discovered'};", role)
        offline_helper = self._function_body("machineIsOffline")
        self.assertIn("if(machine.online===false) return true;", offline_helper)
        self.assertIn("return false;", offline_helper)
        self.assertNotIn("w.name", role)
        self.assertNotIn("String((w&&w.name)", self.html)

    def test_worker_ladder_can_corroborate_active_placement(self):
        ladder = self._function_body("findLadder")
        role = self._function_body("roleForMachine")
        active = self._function_body("ladderRowActive")

        self.assertIn("worker_ladder", ladder)
        self.assertIn("state==='ACTIVEWORKER'", active)
        self.assertIn("row.serving===true", active)
        self.assertIn("row.inference_member===true", active)
        self.assertIn("activeByLadder", role)
        self.assertIn("ladderState==='QUARANTINED'", role)

    def test_machine_health_rendering_respects_offline_and_reachable_mobile(self):
        html = self.html
        self.assertIn("const offline=machineIsOffline(m);", html)
        self.assertIn("offline?'PRIVATELM: OFFLINE':'PRIVATELM: ONLINE · NOT RPC'", html)
        self.assertIn("RPC WORKER: READY", html)
        self.assertIn("RPC WORKER: UNAVAILABLE", html)
        self.assertIn("const role=roleForMachine(m,data);", html)
        self.assertIn('<span class="role-chip ${role.cls}">', html)


if __name__ == "__main__":
    unittest.main()
