// The same renderer drives the interactive demo and the guided video.
(function(D){
  const white='#f3f8f7',mint='#89f4d3',dim='#a2b8bc',sub='#789497',line='#294044',
        bg='#091113',card='#101e21',orange='#ffad82',blue='#91bdff';
  const threshold=.786915773153305;
  const clips=['Healthy','Fault A','Fault B'],modes=['M1 · FP32','M2 · INT8'];
  const buttons=[
    [48,107,124,47,'Healthy'],[177,107,120,47,'Fault A'],[302,107,120,47,'Fault B'],
    [473,107,110,47,'Clean'],[588,107,110,47,'0 dB'],
    [744,107,140,47,modes[0]],[889,107,140,47,modes[1]],[1056,107,176,47,'Run model'],
    [992,20,240,46,'CPU comparison']
  ];
  D.buttons=buttons;
  D.threshold=threshold;
  D.source=s=>D.examples[s.clip*2+s.noise];
  D.status=(s,v)=>{
    const alarm=v>=threshold, fault=s.clip!==0;
    return {alarm,correct:alarm===fault,name:alarm?(fault?'Fault detected':'False alarm'):(fault?'Missed fault':'Correct rejection')};
  };
  function buildHeatmap(make,c){
    const a=make(313,128),ctx=a.getContext('2d'),img=ctx.createImageData(313,128);
    const colors=[[14,22,39],[35,39,84],[94,58,139],[185,74,139],[251,144,98],[255,237,165]];
    for(let i=0;i<313;i++)for(let m=0;m<128;m++){
      const p=4*(i+(127-m)*313);
      const t=Math.min(4.9999,Math.max(0,(c.image[i*128+m]/255*42)/42*5));
      const k=Math.floor(t);
      for(let j=0;j<3;j++)img.data[p+j]=Math.round(colors[k][j]+(t-k)*(colors[k+1][j]-colors[k][j]));
      img.data[p+3]=255;
    }
    ctx.putImageData(img,0,0);return a;
  }
  D.draw=function(canvas,s,make){
    const ctx=canvas.getContext('2d'), c=D.source(s);
    const txt=(str,x,y,sz=18,color=white,weight=400,align='left',max=1220)=>{
      ctx.font=weight+' '+sz+'px Arial, sans-serif';ctx.textBaseline='middle';ctx.textAlign=align;
      ctx.fillStyle=color;ctx.fillText(str,x,y,max);
    };
    const rect=(x,y,w,h,color,r=0,stroke=null)=>{
      ctx.beginPath();if(r)ctx.roundRect(x,y,w,h,r);else ctx.rect(x,y,w,h);
      ctx.fillStyle=color;ctx.fill();if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1;ctx.stroke()}
    };
    function tag(v,x,y,col=dim){txt(v,x,y,14,col,700)}
    const stroke=(x,y,x2,y2,col=line,l=1)=>{
      ctx.strokeStyle=col;ctx.lineWidth=l;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.stroke();
    };
    rect(0,0,1280,720,bg);
    [12,24,36,17,28,12].forEach((a,i)=>rect(48+7*i,43-a/2,3.5,a,mint,2));
    txt('MachineEar',105,43,30,white,700);
    stroke(300,27,300,59);txt(s.compare?'Deployment benchmarks':'Fan anomaly detector',323,44,21,dim);
    txt('DCASE FAN    /    SEED 11',954,43,14,dim,700,'right');
    stroke(48,84,1232,84);
    const selected=[s.clip,3+s.noise,5+s.mode];
    buttons.forEach(([x,y,w,h,label],i)=>{
      if(s.compare&&i!==8)return;
      let active=selected.includes(i),primary=i===7;
      if(i===8)label=s.compare?'Back to detector':'CPU comparison';
      if(i===7&&s.busy)label='Running…';
      rect(x,y,w,h,primary?mint:active?'#143832':card,9,active?'#589e8f':primary?null:line);
      txt(label,x+w/2,y+h/2,18,primary?bg:active?mint:white,primary||active?700:500,'center',w-18);
    });
    function caption(head,msg){
      rect(48,614,1184,78,'#102526',12);
      rect(48,630,4,46,mint,2);
      txt(head,71,653,18,mint,700,'left',180);
      txt(msg,267,653,21,white,400,'left',939)
    }
    if(s.compare){
      txt('What changed after quantization?',48,137,36,white,700);
      txt('Intel Core i7-10700K    /    TensorFlow Lite    /    1 CPU thread    /    1,000 calls per export',49,187,18,dim);
      rect(48,223,1184,362,card,16,line);
      ['Metric','M1 · FP32','M2 · INT8','Change'].forEach((v,i)=>txt(v,[78,520,792,1048][i],262,19,i?mint:dim,700));
      const rows=[
        ['File size','188,280 bytes','126,912 bytes','33% smaller'],
        ['Median time per patch','0.0393 ms','0.0528 ms','34% slower'],
        ['Median time per clip','20.2 ms','28.7 ms','8.5 ms longer'],
        ['Mean pAUC at 0 dB¹','0.4918','0.4863','−0.54 pts']
      ];
      rows.forEach((row,j)=>{
        stroke(78,291+j*60,1203,291+j*60);
        row.forEach((v,i)=>txt(v,[78,520,792,1048][i],321+j*60,21,i===3?(j===0?mint:orange):white,i?600:400))
      });
      txt('¹ Three training seeds for pAUC. File size and CPU measurements use seed 11. Times come from the original benchmark.',78,557,16,dim);
      caption('Trade-off','Full INT8 saved storage but increased processing time on this CPU.');
      return;
    }
    rect(48,178,747,414,card,16,line);rect(817,178,415,414,card,16,line);
    txt(c.file,72,212,18,white,600,'left',526);txt('16 kHz   /   10 s',771,212,16,dim,400,'right');
    stroke(72,238,771,238);tag('WAVEFORM',72,264);rect(608,247,163,32,'#1c3636',7);txt(s.scan!=null?'Stop playback':'Play 4 s excerpt',689,264,15,mint,600,'center');
    const px=72,w=699;
    rect(px,285,w,83,'#091719',6);
    stroke(px,326.5,px+w,326.5,'#1b5048');
    for(let i=0;i<500;i++){
      let height=Math.max(1,c.wave[i]*104);
      rect(px+i*w/500,326.5-height,1.06,height*2,mint);
    }
    tag('LOG-MEL SPECTROGRAM',72,393);
    txt('128 Mel bins   /   313 frames',771,393,15,dim,400,'right');
    if(!c.heat)c.heat=buildHeatmap(make,c);
    ctx.drawImage(c.heat,px,413,w,128);
    for(let j=0;j<=5;j++)txt(j*2+' s',px+j*w/5,564,14,dim,400,j===0?'left':j===5?'right':'center');
    if(s.scan!=null){
      let x=px+w*s.scan;
      for(let [y,h] of [[285,83],[413,128]]){
        rect(x,y,px+w-x,h,'#04131755');rect(x-1,y,2,h,white);
      }
    }
    tag('RECONSTRUCTION ERROR',843,216);txt(s.mode?'INT8':'FP32',1204,216,16,mint,700,'right');
    const ready=s.score!=null, result=ready?D.status(s,s.score):null;
    const tone=ready?(result.correct?mint:orange):dim;
    txt(ready?s.score.toFixed(3):'—',843,282,66,ready?white:sub,600);
    txt('Mean squared error  /  309 patches',843,335,17,dim);
    stroke(843,365,1206,365);
    txt('Alarm threshold',843,396,19,dim);txt(threshold.toFixed(3),1206,396,21,white,700,'right');
    txt('True label',843,438,19,dim);txt(s.clip?'Faulty':'Healthy',1206,438,21,white,700,'right');
    rect(842,475,365,92,ready?(result.correct?'#123530':'#3b2b25'):'#19292e',12);
    tag(ready?(result.alarm?'ALARM ON':'ALARM OFF'):s.busy?'ANALYZING':'MODEL READY',862,500,tone);
    txt(ready?result.name:s.busy?'Scoring patches…':'Run to see the result',862,538,26,ready?tone:white,600);
    const msg=ready?(s.noise&&!s.clip&&result.alarm?'Noise pushed the healthy fan above the threshold. This is a false alarm.':result.alarm?'The score crossed the threshold. The detector flagged the fault.':s.clip?'The fault stayed below the threshold. The detector missed it.':'The healthy fan scored below the threshold, so the detector stayed quiet.'):'Select a fan and noise condition, then run the model. Scores at or above 0.787 trigger an alarm.';
    caption(s.head|| (ready?'Interpretation':'How to test'),s.caption||msg);
  }
})(globalThis.MACHINEEAR);
