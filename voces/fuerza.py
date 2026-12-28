"""Voz del locutor del banco abierto SLR61 de Google (voluntarios de Buenos Aires, CC BY-SA 4.0), con mas fuerza.
Igual que locutor.py, pero la referencia se arma con las tomas mas enérgicas del mismo locutor
(mas volumen, mas variacion de tono y mas ritmo). Despues transcribe cada toma con tiempos por palabra."""
import re,json,os,glob,csv,collections,numpy as np,torch,soundfile as sf,librosa,time,random
from qwen_tts import Qwen3TTSModel
W='/tmp/c';O='voces/fuerza';os.makedirs(O,exist_ok=True)
F={os.path.basename(f)[:-4]:f for f in glob.glob(W+'/**/*.wav',recursive=True)}
S=collections.defaultdict(list)
for r in csv.reader(open(W+'/i.tsv',encoding='utf8'),delimiter='\t',quoting=csv.QUOTE_NONE):
    n,t=r[0].strip(),r[-1].strip()
    if n in F:S[n.split('_')[1]].append((n,t))
P=json.load(open('voces/fuerza.json',encoding='utf8'));B={}
LOTE=int(os.environ.get('LOTE','1'));PARTE=int(os.environ.get('PARTE','0'));PARTES=int(os.environ.get('PARTES','1'))
P=[v for v in P if v.get('lote',1)==LOTE];P=[v for i,v in enumerate(P) if i%PARTES==PARTE]
def ref(s,k=0,seg=14,modo='fuerza'):
    if (s,k,modo) in B:return B[s,k,modo]
    random.seed(7+k);c=[]
    for n,t in random.sample(S[s],min(60,len(S[s]))):
        y,_=librosa.load(F[n],sr=16000);y,_=librosa.effects.trim(y,top_db=35)
        if len(y)<16000*1.5:continue
        p,_,_=librosa.pyin(y,fmin=55,fmax=320,sr=16000);p=p[~np.isnan(p)]
        if len(p)<30:continue
        rms=librosa.feature.rms(y=y)[0];db=20*np.log10(rms+1e-6)
        sc=len(t)/(len(y)/16000)/3+14*np.std(np.log2(p/np.median(p)))+0.08*np.std(db[db>-45])+1.5*np.log2(np.median(p)/90)
        if '!' in t or '¡' in t or '?' in t:sc+=1.0
        if modo=='porteno':
            tl=t.lower();sc+=0.9*(tl.count('ll')+len(re.findall(r'\by\b|[aeiou]y[aeiou]',tl)))+0.6*len(t)/(len(y)/16000)/3
        c.append((sc,n,t))
    c.sort(reverse=True);y=[];tx=[];d=0
    for x in c:
        if d>seg:break
        a,_=librosa.load(F[x[1]],sr=24000);a,_=librosa.effects.trim(a,top_db=35);y+=[a,np.zeros(3600)];tx.append(x[2].rstrip('.')+'.');d+=len(a)/24000
    y=np.concatenate(y);f=f'/tmp/r_{s}_{k}_{modo}.wav';sf.write(f,y/np.abs(y).max()*.9,24000)
    PARTE==0 and sf.write(f'{O}/ref_{s}_{k}_{modo}.wav',y/np.abs(y).max()*.9,24000);B[s,k,modo]=(f,' '.join(tx));return B[s,k,modo]
torch.set_num_threads(os.cpu_count())
m=Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-Base',device_map='cpu',dtype=torch.float32)
hechas=[]
for v in P:
    f=f"{O}/{v['id']}.wav"
    if os.path.exists(f):continue
    try:
        r,tx=ref(v.get('s','01523'),v.get('k',0),modo=v.get('modo','fuerza'));t=time.time();torch.manual_seed(v.get('seed',1))
        w,sr=m.generate_voice_clone(text=v['t'],language='Spanish',max_new_tokens=900,ref_audio=r,ref_text=tx,temperature=v.get('temp',.9))
        sf.write(f,w[0],sr);hechas.append(f);print('voz',v['id'],round(len(w[0])/sr,1),'s en',round(time.time()-t),flush=True)
    except Exception as e:print('fallo',v['id'],e,flush=True)
del m
try:
    from faster_whisper import WhisperModel
    wm=WhisperModel('small',device='cpu',compute_type='int8')
    for f in [f'{O}/{v["id"]}.wav' for v in P if os.path.exists(f'{O}/{v["id"]}.wav')]:
        j=f[:-4]+'.json'
        if os.path.basename(f).startswith('ref_') or os.path.exists(j):continue
        segs,_=wm.transcribe(librosa.load(f,sr=16000)[0],language='es',word_timestamps=True,vad_filter=False)
        pal=[{'w':x.word.strip(),'a':round(x.start,3),'b':round(x.end,3)} for s in segs for x in s.words]
        json.dump(pal,open(j,'w',encoding='utf8'),ensure_ascii=False);print('tiempos',os.path.basename(f),' '.join(p['w'] for p in pal),flush=True)
except Exception as e:print('fallo transcripcion',e,flush=True)
