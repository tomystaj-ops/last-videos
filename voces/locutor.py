"""Voces creadas desde el corpus abierto SLR61 de Google (voluntarios de Buenos Aires, CC BY-SA 4.0)."""
import json,os,glob,csv,collections,numpy as np,torch,soundfile as sf,librosa,time,random
from qwen_tts import Qwen3TTSModel
W='/tmp/c';O='voces/locutor';os.makedirs(O,exist_ok=True)
F={os.path.basename(f)[:-4]:f for f in glob.glob(W+'/**/*.wav',recursive=True)}
S=collections.defaultdict(list)
for r in csv.reader(open(W+'/i.tsv',encoding='utf8'),delimiter='\t',quoting=csv.QUOTE_NONE):
    n,t=r[0].strip(),r[-1].strip()
    if n in F:S[n.split('_')[1]].append((n,t))
P=json.load(open('voces/locutor.json',encoding='utf8'));B={}
def ref(s,k=0):
    if (s,k) in B:return B[s,k]
    random.seed(3+k);c=[]
    for n,t in random.sample(S[s],min(24,len(S[s]))):
        y,_=librosa.load(F[n],sr=16000);y,_=librosa.effects.trim(y,top_db=35);p,_,_=librosa.pyin(y,fmin=55,fmax=300,sr=16000);p=p[~np.isnan(p)]
        if len(p)<30:continue
        c.append((len(t)/(len(y)/16000)/3+12*np.std(np.log2(p/np.median(p))),n,t))
    c.sort(reverse=True);y=[];tx=[];d=0
    for x in c:
        if d>12:break
        a,_=librosa.load(F[x[1]],sr=24000);a,_=librosa.effects.trim(a,top_db=35);y+=[a,np.zeros(4800)];tx.append(x[2].rstrip('.')+'.');d+=len(a)/24000
    y=np.concatenate(y);f=f'/tmp/r_{s}_{k}.wav';sf.write(f,y/np.abs(y).max()*.9,24000);B[s,k]=(f,' '.join(tx));return B[s,k]
torch.set_num_threads(os.cpu_count())
m=Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-Base',device_map='cpu',dtype=torch.float32)
for v in P:
    f=f"{O}/{v['id']}.wav"
    if os.path.exists(f):continue
    try:
        r,tx=ref(v['s'],v.get('k',0));t=time.time();torch.manual_seed(v.get('seed',1))
        w,sr=m.generate_voice_clone(text=v['t'],language='Spanish',max_new_tokens=700,ref_audio=r,ref_text=tx,temperature=v.get('temp',.9))
        sf.write(f,w[0],sr);print('voz',v['id'],round(len(w[0])/sr,1),'s en',round(time.time()-t),flush=True)
    except Exception as e:print('fallo',v['id'],e,flush=True)
