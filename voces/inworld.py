"""Genera las voces de voces/inworld.json con Inworld. La clave vive solo en los secretos de GitHub (INWORLD_API_KEY)."""
import base64, json, os, sys, urllib.error, urllib.request
clave = os.environ.get("INWORLD_API_KEY", "").strip()
if not clave:
    print("Falta el secreto INWORLD_API_KEY"); sys.exit(0)
os.makedirs("voces/inworld", exist_ok=True)
if os.environ.get("LISTAR"):
    for u in ("https://api.inworld.ai/voices/v1/voices?languages=ES_ES&pageSize=200", "https://api.inworld.ai/tts/v1/voices"):
        try: open("voces/inworld/lista.json", "wb").write(urllib.request.urlopen(urllib.request.Request(u, headers={"Authorization": "Basic " + clave}), timeout=60).read()); print("lista de", u); break
        except urllib.error.HTTPError as e: print("lista fallo", u, e.code)
for p in json.load(open("voces/inworld.json")):
    sal = f"voces/inworld/{p['id']}.wav"
    if os.path.exists(sal): continue
    cuerpo = {"text": p["t"], "modelId": "inworld-tts-2", "language": "es-AR",
              "audioConfig": {"audioEncoding": "WAV", "sampleRateHertz": 44100, "speakingRate": p.get("vel", 1.0)}}
    if "d" in p: cuerpo["voiceDesign"] = {"designPrompt": p["d"]}
    else: cuerpo["voiceId"] = p["v"]
    r = urllib.request.Request("https://api.inworld.ai/tts/v1/voice", json.dumps(cuerpo).encode(),
                               {"Authorization": "Basic " + clave, "Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(r, timeout=120))
        open(sal, "wb").write(base64.b64decode(d["audioContent"])); print("voz", p["id"], d.get("usage"))
    except urllib.error.HTTPError as e:
        print("fallo", p["id"], e.code, e.read()[:300].decode(errors="replace"))
