"""Genera voces con Qwen3-TTS (Apache 2.0) en la CPU de GitHub."""
import json, os, time, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel
torch.set_num_threads(os.cpu_count())
P = json.load(open('voces/pedido.json'))
m = Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign', device_map='cpu', dtype=torch.float32)
for v in P['voces']:
    t = time.time(); torch.manual_seed(v.get('seed', 1))
    w, sr = m.generate_voice_design(text=P['texto'], language='Spanish', instruct=v['instruct'], max_new_tokens=700)
    f = f"voces/{P['id']}_{v['id']}.wav"; sf.write(f, w[0], sr); print(f, round(len(w[0]) / sr, 1), 's de audio en', round(time.time() - t), 's', flush=True)
