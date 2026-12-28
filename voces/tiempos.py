"""Transcribe las voces de voces/fuerza con tiempos por palabra (para los subtitulos y para comprobar que se entiendan)."""
import glob, json, os, librosa
from faster_whisper import WhisperModel
m = WhisperModel(os.environ.get('MODELO', 'small'), device='cpu', compute_type='int8')
for f in sorted(glob.glob('voces/fuerza/*.wav')):
    j = f[:-4] + '.json'
    if os.path.basename(f).startswith('ref_') or os.path.exists(j): continue
    a, _ = librosa.load(f, sr=16000)
    segs, _ = m.transcribe(a, language='es', word_timestamps=True, vad_filter=False, beam_size=5)
    pal = [{'w': x.word.strip(), 'a': round(x.start, 3), 'b': round(x.end, 3)} for s in segs for x in s.words]
    json.dump(pal, open(j, 'w', encoding='utf8'), ensure_ascii=False)
    print('tiempos', os.path.basename(f), ' '.join(p['w'] for p in pal), flush=True)
