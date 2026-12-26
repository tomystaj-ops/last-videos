"""Voces creadas desde el corpus abierto SLR61 de Google (voluntarios de Buenos Aires, CC BY-SA 4.0)."""
import os,glob,csv,collections,numpy as np,torch,soundfile as sf,librosa,time,random
from qwen_tts import Qwen3TTSModel
W='/tmp/c';O='voces/porteno';os.makedirs(O,exist_ok=True)
F={os.path.basename(f)[:-4]:f for f in glob.glob(W+'/**/*.wav',recursive=True)}
S=collections.defaultdict(list)
for r in csv.reader(open(W+'/i.tsv',encoding='utf8'),delimiter='\t',quoting=csv.QUOTE_NONE):
    n,t=r[0].strip(),r[-1].strip()
    if n in F:S[n.split('_')[1]].append((n,t))
print('hombres',len(S),flush=True);R=[]
for s,L in S.items():
    random.seed(3);c=[]
    for n,t in random.sample(L,min(18,len(L))):
        y,_=librosa.load(F[n],sr=16000);y,_=librosa.effects.trim(y,top_db=35);p,_,_=librosa.pyin(y,fmin=65,fmax=350,sr=16000);p=p[~np.isnan(p)]
        if len(p)<30:continue
        c.append((len(t)/(len(y)/16000),np.median(p),12*np.std(np.log2(p/np.median(p))),n,t,len(y)/16000))
    if len(c)<6:continue
    R.append((s,*[float(np.median([x[i] for x in c])) for i in range(3)],c))
def nota(r):return (r[1]-15)/2+min(r[3],5)-abs(r[2]-135)/18
R.sort(key=nota,reverse=True)
for r in R:print('hablante',r[0],'letras/s %.1f tono %.0f variacion %.1f nota %.1f'%(r[1],r[2],r[3],nota(r)),flush=True)
torch.set_num_threads(os.cpu_count())
m=Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-Base',device_map='cpu',dtype=torch.float32)
T="Nadie banca a un arquero antes del partido. Lo bancan después, si ataja. Pero vos estás antes que los guantes, y eso no nos lo vamos a olvidar. Somos Last."
for i,r in enumerate(R[:6],1):
    c=sorted(r[4],key=lambda x:-(x[0]/3+x[2]));y=[];tx=[];d=0
    for x in c:
        if d>11:break
        a,_=librosa.load(F[x[3]],sr=24000);a,_=librosa.effects.trim(a,top_db=35);y+=[a,np.zeros(6000)];tx.append(x[4].rstrip('.')+'.');d+=len(a)/24000
    y=np.concatenate(y);sf.write('/tmp/r.wav',y/np.abs(y).max()*.9,24000);t=time.time();torch.manual_seed(20+i)
    try:
        w,sr=m.generate_voice_clone(text=T,language='Spanish',max_new_tokens=400,ref_audio='/tmp/r.wav',ref_text=' '.join(tx),temperature=.9)
        sf.write(f'{O}/voz_{i}_{r[0]}.wav',w[0],sr);print('voz',i,r[0],round(len(w[0])/sr,1),'s en',round(time.time()-t),flush=True)
    except Exception as e:print('fallo',i,e,flush=True)
