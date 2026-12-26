"""Voz de Tomy (con su permiso): la referencia llega cifrada para una llave que vive solo en esta maquina."""
import os,subprocess as S,time,json,glob,torch,soundfile as sf
from qwen_tts import Qwen3TTSModel
D='voces/sesion';T='/tmp/v';os.makedirs(T,exist_ok=True)
def sh(c):return S.run(c,shell=True,check=False,capture_output=True,text=True)
def push(m):
    for _ in range(6):
        sh(f'git add {D}; git commit -qm "{m}"; git pull -q --rebase')
        if sh('git push -q').returncode==0:return
        time.sleep(4)
sh(f'openssl genrsa -out {T}/k.pem 3072; openssl rsa -in {T}/k.pem -pubout -out {D}/maquina.pub');push('Llave temporal')
torch.set_num_threads(os.cpu_count())
m=Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-Base',device_map='cpu',dtype=torch.float32)
print('modelo listo',flush=True)
hecho=set();t0=time.time();ult=t0
while time.time()-t0<100*60 and time.time()-ult<30*60:
    sh('git pull -q --rebase')
    for k in sorted(glob.glob(f'{D}/pedido_*.key')):
        n=k[:-4]
        if n in hecho:continue
        hecho.add(n);b=os.path.basename(n);W=f'{T}/{b}';os.makedirs(W+'/out',exist_ok=True)
        r=sh(f'openssl pkeyutl -decrypt -inkey {T}/k.pem -in {k} -out {W}/c && openssl enc -d -aes-256-cbc -pbkdf2 -pass file:{W}/c -in {n}.enc | tar x -C {W}')
        if r.returncode:print('no abre',b,flush=True);continue
        for v in json.load(open(f'{W}/pedido.json')):
            try:
                a=time.time();torch.manual_seed(v.get('seed',1))
                w,sr=m.generate_voice_clone(text=v['texto'],language='Spanish',max_new_tokens=600,ref_audio=f"{W}/{v['ref']}",ref_text=v.get('ref_text'),x_vector_only_mode=v.get('solo_timbre',False),**v.get('op',{}))
                sf.write(f"{W}/out/{v['id']}.wav",w[0],sr);print(b,v['id'],round(len(w[0])/sr,1),'s en',round(time.time()-a),flush=True)
            except Exception as e:print('fallo',v.get('id'),type(e).__name__,str(e)[:200],flush=True)
        sh(f'openssl rand -hex 32 > {W}/o; openssl pkeyutl -encrypt -pubin -inkey {D}/yo.pub -in {W}/o -out {D}/listo_{b}.key; tar c -C {W}/out . | openssl enc -aes-256-cbc -pbkdf2 -pass file:{W}/o -out {D}/listo_{b}.enc')
        push('Voz lista');ult=time.time()
    time.sleep(6)
sh(f'git rm -rq --ignore-unmatch {D}/maquina.pub');push('Fin de sesion')
