# Une la voz de cada reel con su video, su musica y sus efectos.
import json,subprocess,sys,numpy as np,soundfile as sf
def rv(x): return np.sqrt((x[abs(x)>.012]**2).mean())
for l in open('armar/links.txt'):
    k,u=l.strip().split(' ',1);d='armar/'+k
    subprocess.run(['curl','-fsSL','--retry','3','-o',f'/tmp/{k}.mp3',u],check=True)
    J=json.load(open(d+'.json'));SR=J['sr'];S=J['seg']
    subprocess.run(['ffmpeg','-y','-v','error','-i',f'/tmp/{k}.mp3','-ac','1','-ar',str(SR),f'/tmp/{k}.wav'],check=True)
    x,_=sf.read(f'/tmp/{k}.wav');mu,_=sf.read(d+'_musica.flac');mu=mu*J['q'];bed,_=sf.read(d+'_fx.flac');m=min(len(mu),len(bed));mu=mu[:m];bed=bed[:m];vo=np.zeros(m)
    for i,(p,q) in enumerate(S):
        p=max(0,p-.06,(S[i-1][1]+p)/2 if i else 0);q=min(q+.10,(S[i+1][0]+q)/2 if i+1<len(S) else len(x)/SR)
        y=x[int(p*SR):int(q*SR)].copy();f=int(.012*SR);y[:f]*=np.linspace(0,1,f);y[-f:]*=np.linspace(1,0,f);a=int((J['st'][i]+.06)*SR);y=y[:m-a];vo[a:a+len(y)]+=y
    act=(abs(vo)>.012).astype(float);w=int(.35*SR);box=lambda z,n:np.convolve(z,np.ones(n)/n,'same')
    en=box(np.clip(box(act,w)*3,0,1),int(.12*SR));vo*=.16/rv(vo)
    a=vo[:,None]+mu*(1-.68*en)[:,None]+bed[:,None]*(1-.7*en)[:,None]*.75;a=np.tanh(a*1.15);a*=.9/abs(a).max()
    sf.write(f'/tmp/{k}_mix.wav',a,SR)
    subprocess.run(['ffmpeg','-y','-v','error','-i',d+'.mp4','-i',f'/tmp/{k}_mix.wav','-map','0:v','-map','1:a','-c:v','copy','-af','loudnorm=I=-14:TP=-1.5','-ar','44100','-c:a','aac','-b:a','192k','-movflags','+faststart','-shortest',f'e_{k}.mp4'],check=True);print('listo',k)
