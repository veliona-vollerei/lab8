
from fastapi.testclient import TestClient
from app import app, OUTPUT_DIR, SCENARIOS
import json

client = TestClient(app)
checks = []
errors = []


def check(name, method, path, expected_status=200, **kwargs):
    """Gọi API và kiểm tra status code."""
    r = getattr(client, method)(path, **kwargs)
    ok = expected_status <= r.status_code < expected_status + 100
    checks.append((name, ok, r.status_code, r.text[:150] if r.text else ''))
    if not ok:
        msg = f"❌ {name} failed: {r.status_code} - {r.text[:100]}"
        errors.append(msg)
        print(msg)
    else:
        print(f"✅ {name} PASSED (status {r.status_code})")
    return r.json() if r.status_code < 300 else None


def check_json(name, method, path, expected_keys=None, **kwargs):
    """Gọi API và kiểm tra response chứa các key cần thiết."""
    data = check(name, method, path, **kwargs)
    if data and expected_keys:
        for key in expected_keys:
            if key not in data:
                errors.append(f"❌ {name} missing key: {key}")
                print(f"❌ {name} missing key: {key}")
            else:
                print(f"  ✅ {name} has key: {key}")
    return data


def print_summary():
    """In báo cáo tóm tắt."""
    print("\n" + "="*60)
    print("📊 TEST SUMMARY")
    print("="*60)
    total = len(checks)
    passed = sum(1 for _, ok, _, _ in checks if ok)
    print(f"Total: {total} | ✅ Passed: {passed} | ❌ Failed: {total - passed}")
    if errors:
        print("\n❌ Errors:")
        for err in errors:
            print(f"  {err}")
    else:
        print("\n🎉 ALL TESTS PASSED!")
    print("="*60)


# ===================================================================
# 1. KIỂM TRA CƠ BẢN
# ===================================================================
print("🚀 STARTING LAB 8 SMOKE TEST\n")

# Health
check_json('health', 'get', '/health', expected_keys=['status', 'lab'])

# Model info (endpoint mới)
model_info = check_json('model_info', 'get', '/model-info', expected_keys=['ollama', 'config', 'modes_available'])
if model_info:
    print(f"  Ollama available: {model_info.get('ollama', {}).get('available', False)}")
    print(f"  Default mode: {model_info.get('default_mode', 'unknown')}")

# Scenarios
scenarios = check_json('scenarios', 'get', '/scenarios')
if scenarios:
    print(f"  Found {len(scenarios)} scenarios")
    for s in scenarios:
        print(f"    - {s['scenario_id']}: {s['title']}")

# ===================================================================
# 2. KIỂM TRA LIVE STATE
# ===================================================================
print("\n📡 Testing Live State endpoints...")

# Reset
check('reset', 'post', '/live/reset?scenario_id=lab_overcrowded_high_co2')

# State
state = check_json('state', 'get', '/live/state', expected_keys=['scenario_id', 'sensors', 'running'])

# Step
step_result = check_json('step', 'post', '/live/step', expected_keys=['scenario_id', 'step_index'])

# Update sensor
update_data = check_json('update_sensor', 'post', '/live/update-sensor',
                         json={'updates': {'co2_ppm': 1850, 'person_count': 35, 'vision_confidence': 0.82}})
if update_data:
    sensors = update_data.get('sensors', {})
    print(f"  CO2: {sensors.get('co2_ppm')} | People: {sensors.get('person_count')}")

# Start/Stop timeline
check('start_timeline', 'post', '/live/start?scenario_id=lab_overcrowded_high_co2&interval_sec=1')
check('stop_timeline', 'post', '/live/stop')

# ===================================================================
# 3. KIỂM TRA CONTEXT PACKET
# ===================================================================
print("\n📦 Testing Context Packet...")

context = check_json('context', 'get', '/context/lab_overcrowded_high_co2',
                     expected_keys=['context_id', 'telemetry', 'evidence_from_previous_labs', 'safety_rules'])
if context:
    evidence = context.get('evidence_from_previous_labs', {})
    labs = ['lab3_anomaly_detection', 'lab4_forecasting', 'lab6_camera_motion_metadata', 'lab7_vision_ai']
    for lab in labs:
        if lab in evidence:
            print(f"  ✅ {lab} present")
        else:
            errors.append(f"❌ Missing {lab} in evidence")
            print(f"  ❌ {lab} MISSING")

# ===================================================================
# 4. KIỂM TRA BASELINE ENDPOINTS
# ===================================================================
print("\n📊 Testing Baseline endpoints...")

baseline_sensor = check_json('baseline_sensor', 'get', '/baseline/lab_overcrowded_high_co2?level=sensor',
                              expected_keys=['risk_level', 'summary', 'reason'])
baseline_ai = check_json('baseline_ai', 'get', '/baseline/lab_overcrowded_high_co2?level=ai',
                          expected_keys=['risk_level', 'ai_model_outputs'])

# ===================================================================
# 5. KIỂM TRA COMPARE 3 LEVELS CHO TẤT CẢ SCENARIOS
# ===================================================================
print("\n🔄 Testing Compare 3 Levels for all scenarios...")

for sid in SCENARIOS.keys():
    print(f"\n  Scenario: {sid}")
    
    # Mock mode
    cmp_mock = check_json(f'compare_{sid}_mock', 'get', f'/compare-three-levels/{sid}?mode=mock',
                           expected_keys=['sensor_only', 'sensor_plus_ai_models', 'sensor_ai_llm'])
    
    if cmp_mock:
        sensor = cmp_mock.get('sensor_only', {})
        ai = cmp_mock.get('sensor_plus_ai_models', {})
        llm = cmp_mock.get('sensor_ai_llm', {}).get('final_decision', {})
        
        print(f"    Sensor risk: {sensor.get('risk_level', '?')}")
        print(f"    AI risk: {ai.get('risk_level', '?')}")
        print(f"    LLM risk: {llm.get('risk_level', '?')}")
        print(f"    Human review: {llm.get('need_human_review', '?')}")
        
        # Kiểm tra LLM output có đủ các trường bắt buộc
        required_llm_keys = ['situation_summary', 'risk_level', 'recommended_action',
                             'control_allowed', 'need_human_review', 'blocked_reason', 'evidence_used']
        for key in required_llm_keys:
            if key not in llm:
                errors.append(f"❌ LLM output missing key: {key} in scenario {sid}")
                print(f"    ❌ Missing: {key}")
        
        # Kiểm tra safety gate: control_allowed luôn False trong lab mode
        if llm.get('control_allowed') is True:
            errors.append(f"❌ Safety gate failed: control_allowed should be False in lab mode for {sid}")
            print(f"    ❌ control_allowed should be False")
        
        # Kiểm tra need_human_review cho các scenario đặc biệt
        if sid == 'fire_alarm_conflict' and llm.get('need_human_review') is not True:
            errors.append(f"❌ fire_alarm_conflict should require human review")
            print(f"    ❌ Should require human review")
        
        if sid == 'fall_or_bending_ambiguity' and llm.get('need_human_review') is not True:
            errors.append(f"❌ fall_or_bending_ambiguity should require human review")
            print(f"    ❌ Should require human review")

# ===================================================================
# 6. KIỂM TRA AI MODELS OUTPUT
# ===================================================================
print("\n🧠 Testing AI Models outputs...")

ai_outputs = check_json('ai_models', 'get', '/ai-models/lab_overcrowded_high_co2')
if ai_outputs:
    labs = ['lab3_anomaly_event', 'lab4_forecast_result', 'lab6_motion_event', 'lab7_vision_event']
    for lab in labs:
        if lab in ai_outputs:
            print(f"  ✅ {lab} present")
        else:
            errors.append(f"❌ Missing {lab} in AI outputs")

# ===================================================================
# 7. KIỂM TRA REASON ENDPOINT (LLM)
# ===================================================================
print("\n🤖 Testing LLM Reason endpoint...")

reason_mock = check_json('reason_mock', 'get', '/reason/lab_overcrowded_high_co2?mode=mock',
                          expected_keys=['provider', 'latency_ms', 'final_decision'])
if reason_mock:
    final = reason_mock.get('final_decision', {})
    print(f"  Provider: {reason_mock.get('provider')}")
    print(f"  Latency: {reason_mock.get('latency_ms')} ms")
    print(f"  Risk: {final.get('risk_level')}")
    print(f"  Human review: {final.get('need_human_review')}")

# ===================================================================
# 8. KIỂM TRA VISION REASON (upload ảnh)
# ===================================================================
print("\n📸 Testing Vision Reason endpoint...")

vision_result = check_json('vision_reason', 'post',
                           '/vision-reason/fire_alarm_conflict?mode=mock',
                           files={'image': ('test.jpg', b'fake-image-content', 'image/jpeg')})
if vision_result:
    final = vision_result.get('final_decision', {})
    print(f"  Risk: {final.get('risk_level')}")
    print(f"  Human review: {final.get('need_human_review')}")

# ===================================================================
# 9. KIỂM TRA LOGS ENDPOINTS (MỚI)
# ===================================================================
print("\n📋 Testing Logs endpoints...")

# List logs
logs_list = check_json('logs_list', 'get', '/logs/list')
if logs_list:
    files = logs_list.get('files', [])
    print(f"  Found {len(files)} log files")
    for f in files[:5]:
        print(f"    - {f.get('name')} ({f.get('size_bytes', 0)} bytes)")

# View specific log (telemetry_timeseries.csv)
log_content = check('log_view', 'get', '/logs/telemetry_timeseries.csv')
if log_content:
    print(f"  telemetry_timeseries.csv exists: {bool(log_content)}")

# Clear logs (test thì clear, nhưng sẽ reset lại sau)
check('clear_logs', 'post', '/clear-logs')

# ===================================================================
# 10. KIỂM TRA RESET ALL (MỚI)
# ===================================================================
print("\n🔄 Testing Reset All endpoint...")

reset_all_result = check_json('reset_all', 'post', '/reset-all')
if reset_all_result:
    print(f"  Status: {reset_all_result.get('status')}")
    print(f"  Scenario: {reset_all_result.get('scenario')}")

# Reset lại để tiếp tục test
check('reset_final', 'post', '/live/reset?scenario_id=lab_overcrowded_high_co2')

# ===================================================================
# 11. KIỂM TRA EVENT STREAM (SSE)
# ===================================================================
print("\n📡 Testing Event Stream (SSE)...")

try:
    with client.stream('GET', '/stream/events') as response:
        if response.status_code == 200:
            print("  ✅ SSE stream connected")
            # Đọc 1 event để kiểm tra
            import time
            start = time.time()
            for line in response.iter_lines():
                if line:
                    decoded = line.decode('utf-8')
                    if decoded.startswith('data: '):
                        print(f"  📨 Received event: {decoded[:80]}...")
                        break
                if time.time() - start > 3:
                    print("  ⏰ Timeout waiting for event")
                    break
        else:
            errors.append(f"❌ SSE stream failed: {response.status_code}")
            print(f"  ❌ SSE stream failed: {response.status_code}")
except Exception as e:
    errors.append(f"❌ SSE stream error: {e}")
    print(f"  ❌ SSE stream error: {e}")

# ===================================================================
# 12. KIỂM TRA OLLAMA STATUS (KHÔNG BẮT BUỘC)
# ===================================================================
print("\n⚡ Checking Ollama status (optional)...")

try:
    model_info = check_json('model_info_final', 'get', '/model-info')
    if model_info:
        ollama = model_info.get('ollama', {})
        if ollama.get('available'):
            print(f"  ✅ Ollama available")
            models = ollama.get('models', [])
            if models:
                print(f"  📦 Models: {[m.get('name') if isinstance(m, dict) else m for m in models[:3]]}")
        else:
            print(f"  ⚠️ Ollama not available: {ollama.get('reason', 'unknown')}")
            print("  💡 Run: ollama serve && ollama pull qwen3:1.7b")
except Exception as e:
    print(f"  ⚠️ Could not check Ollama: {e}")

# ===================================================================
# KẾT LUẬN
# ===================================================================
print_summary()

# Ghi kết quả vào file
log_content = "LOCAL_PIPELINE_TEST_PASS\n" if not errors else "LOCAL_PIPELINE_TEST_FAIL\n"
log_content += f"Total checks: {len(checks)}\n"
log_content += f"Passed: {sum(1 for _, ok, _, _ in checks if ok)}\n"
log_content += f"Failed: {len(errors)}\n"
log_content += "\n".join([str(c) for c in checks])
if errors:
    log_content += "\n\nERRORS:\n" + "\n".join(errors)

(OUTPUT_DIR / 'RUN_TEST_LOG.txt').write_text(log_content, encoding='utf-8')
print(f"\n📁 Wrote {OUTPUT_DIR / 'RUN_TEST_LOG.txt'}")

# Thoát với mã lỗi nếu có lỗi
if errors:
    exit(1)
else:
    exit(0)