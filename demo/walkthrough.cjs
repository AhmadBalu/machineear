// Render the same detector used on GitHub Pages at fixed presentation timestamps.
// Usage: node walkthrough.cjs <output directory>. Requires @napi-rs/canvas.
const fs=require('node:fs'),path=require('node:path'),{createCanvas}=require('@napi-rs/canvas');
for(const module of ['samples','infer','dashboard'])require('../docs/demo/'+module+'.js');
const D=globalThis.MACHINEEAR,canvas=createCanvas(1280,720),ctx=canvas.getContext('2d');
const dir=process.argv[2],fps=15,seconds=76;
const mint='#89f4d3',white='#f2f7f5',dim='#adbec1',orange='#ffad82';
function text(v,x,y,size,color=white,weight=500,max=1130){
 ctx.fillStyle=color;ctx.font=weight+' '+size+'px Arial, sans-serif';
 ctx.textBaseline='middle';ctx.textAlign='left';ctx.fillText(v,x,y,max)
}
function rect(x,y,w,h,col){ctx.fillStyle=col;ctx.fillRect(x,y,w,h)}
function page(t,outro){
 rect(0,0,1280,720,'#091113');
 text('EFFAT UNIVERSITY    /    CS4085    /    GROUP 3',64,61,18,mint,700);
 text('MachineEar',64,174,78,white,700);
 text(outro?'At 0 dB, M1 raised an alarm on every clip.':'Can a small model hear a faulty fan?',65,269,48,white,600);
 text(outro?'100 faults detected  +  100 false alarms  =  50% accuracy':'Three test recordings. Two model formats. One alarm threshold.',66,342,29,outro?orange:dim);
 const data=D.examples[outro?1:0].wave;
 for(let i=0;i<500;i++){
  const a=data[i]*215;
  rect(65+2.3*i,464-a,1.6,a*2,i/500<Math.min(1,t/3.5)?mint:'#285052')
 }
 if(outro){
  text('Next experiment: train with background noise and validate on noisy clips.',65,567,24);
  text('Fan audio and mixes adapted from Nishida et al., DCASE 2026 and 2025 Task 2. CC BY-NC-SA 4.0.',65,631,17,dim);
  text('doi.org/10.5281/zenodo.19336329   /   doi.org/10.5281/zenodo.15097779',65,666,17,dim)
 }else{
  text('Listen for the fan in each four-second excerpt.',65,575,25);
  text('The model scores the full ten-second recording.',65,617,23,dim)
 }
}
const clicks=[[5.8,689,263],[10.7,1145,132],[17,235,130],[17.8,689,263],[22.7,1145,132],[29,354,130],[29.8,689,263],[34.7,1145,132],[40,107,130],[41,645,130],[41.8,689,263],[46.7,1145,132],[53,968,130],[54,1145,132],[60.5,1111,42]];
function pointer(t){
 let p=clicks.findIndex(a=>a[0]>=t);
 if(p<0)p=clicks.length-1;
 let [end,x,y]=clicks[p], [start,x0,y0]=clicks[p-1]||[5,574,300];
 let q=Math.max(0,Math.min(1,(t-end+.65)/.65));q=q*q*(3-2*q);
 let d=t-start;
 if(d>.62&&t<end-.65)return;
 ctx.save();ctx.translate(x0+(x-x0)*q,y0+(y-y0)*q);
 if(d>=0&&d<.42){ctx.beginPath();ctx.arc(0,0,8+62*d,0,Math.PI*2);ctx.strokeStyle='#f2f7f5';ctx.lineWidth=2;ctx.stroke()}
 ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(4,22);ctx.lineTo(10,16);ctx.lineTo(16,27);ctx.lineTo(21,24);ctx.lineTo(15,13);ctx.lineTo(24,11);ctx.closePath();ctx.fillStyle=white;ctx.fill();ctx.strokeStyle='#091113';ctx.lineWidth=1.5;ctx.stroke();ctx.restore()
}
const track=Buffer.alloc(16000*2*seconds);
const scenes=[
 [5,0,0,0,5.8,10.7,'Healthy fan','The model learned to reconstruct healthy fan sounds. Listen to the original recording.'],
 [17,1,0,0,17.8,22.7,'Fault A','This fan has a known fault. We use the same threshold as before.'],
 [29,2,0,0,29.8,34.7,'Fault B','A second faulty fan tests whether M1 catches every fault.'],
 [40,0,1,0,41.8,46.7,'Noise test','Now mix the healthy fan with background noise of equal power.'],
 [53,0,1,1,0,54,'INT8 test','Run the same noisy input through the quantized model.']
];
for(const a of scenes){
 const [start,clip,noise,mode,listen,run]=a,c=D.source({clip,noise});
 if(listen)Buffer.from(c.audio,'base64').copy(track,Math.round(32000*listen));
 const before=performance.now();a.score=D.predict(c,mode?'int8':'fp32');
 a.elapsed=(performance.now()-before)/1000;
 console.error(c.file,c.condition,mode,a.score,a.elapsed)
}
fs.writeFileSync(path.join(dir,'audio.pcm'),track);
function render(t){
 if(t<5||t>=69){page(t>=69?t-69:t,t>=69);return}
 if(t>=60.5){D.draw(canvas,{clip:0,noise:1,mode:1,compare:true},createCanvas);pointer(t);return}
 const a=scenes.filter(v=>v[0]<=t).at(-1),[start,clip,noise,mode,listen,run,head,caption]=a;
 const s={clip,noise:t>=40&&t<41?0:noise,mode,head};
 if(listen&&t>=listen&&t<listen+4)s.scan=(t-listen)/10;
 if(t<run)s.caption=caption;
 else if(t<run+a.elapsed)s.busy=true;
 else{s.score=a.score;
  if(start===53)s.caption='M2 also raised a false alarm. Quantization did not fix the noise problem.';
  if(start===40)s.caption='The same healthy fan went from 0.747 to 12.329. Noise triggered a false alarm.';
 }
 D.draw(canvas,s,createCanvas);pointer(t)
}
for(let i=0;i<seconds*fps;i++){
 render(i/fps);
 if(process.env.PREVIEW&&i%60===0)fs.writeFileSync(path.join(dir,'check'+i+'.png'),canvas.toBuffer('image/png'));
 const buf=canvas.data();
 let pos=0;while(pos<buf.length)pos+=fs.writeSync(1,buf,pos,buf.length-pos);
}
