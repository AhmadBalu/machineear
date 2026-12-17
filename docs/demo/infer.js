// MachineEar seed 11. These are the fused weights and quantization parameters
// of the two TFLite exports. No training or server is required.
(function (data) {
  const unpack=(s,C)=>new C(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
  for(const [mode,ops] of Object.entries(data.models)){
    for(const op of ops){
      op.w=unpack(op.weights,mode==='fp32'?Float32Array:Int8Array);
      op.b=unpack(op.bias,mode==='fp32'?Float32Array:Int32Array);
      op.mul=op.scales.map(s=>Math.fround(op.input[0]*s/op.output[0]));
      op.z=op.input[1]; op.oz=op.output[1];
    }
  }
  for(const c of data.examples){
    c.x=unpack(c.features,Float32Array);
    c.wave=unpack(c.peaks,Float32Array);
    c.image=unpack(c.mel,Uint8Array);
  }
  function requant(x,o,i){
    const v=Math.round(Math.fround(Math.fround(x)*o.mul[i]))+o.oz;
    return Math.max(-128,Math.min(127,v));
  }
  // NHWC, 3x3 depthwise cross-correlation, SAME with right-heavy padding at stride 2.
  function spatial(x,o,width,channels,stride,quant){
    const size=width/stride, y=new Float32Array(5*size*channels);
    let out=0;
    for(let t=0;t<5;t++)for(let j=0;j<size;j++)for(let k=0;k<channels;k++){
      let sum=o.b[k];
      for(let row=Math.max(0,1-t);row<Math.min(3,6-t);row++){
        const base=(t+row-1)*width;
        for(let col=0;col<3;col++){
          const pos=j*stride+col-(stride===1?1:0);
          if(pos>=0 && pos<width)
            sum+=(x[(base+pos)*channels+k]-o.z)*o.w[(3*row+col)*channels+k];
        }
      }
      y[out++]=quant?requant(sum,o,k):sum;
    }
    return y;
  }
  // Dense layers and 1x1 convolutions share the same dot product.
  function dense(x,o,relu,quant){
    const n=o.shape[0],step=o.w.length/n,y=new Float32Array(x.length/step*n);
    let at=0;
    for(let i=0;i<x.length;i+=step)for(let j=0;j<n;j++){
      let sum=o.b[j],k=j*step;
      for(let a=0;a<step;a++)sum+=(x[i+a]-o.z)*o.w[k+a];
      const z=quant?requant(sum,o,j):sum;
      y[at++]=relu?Math.max(o.oz,z):z;
    }
    return y;
  }
  function up(x){
    const y=new Float32Array(x.length*2);
    for(let i=0;i<x.length;i+=16)for(let j=0;j<16;j++)
      y[i*2+j]=y[i*2+j+16]=x[i+j];
    return y;
  }
  function patch(x,ops,q){
    let a=x;
    if(q){
      const [s,z]=ops[0].input;
      a=x.map(v=>Math.max(-128,Math.min(127,Math.round(Math.fround(v/s+z)))));
    }
    a=dense(spatial(a,ops[0],128,1,2,q),ops[1],true,q);
    a=dense(spatial(a,ops[2],64,16,2,q),ops[3],true,q);
    a=dense(dense(a,ops[4],false,q),ops[5],true,q);
    a=dense(spatial(up(a),ops[6],64,16,1,q),ops[7],true,q);
    a=dense(spatial(up(a),ops[8],128,16,1,q),ops[9],true,q);
    a=dense(a,ops[10],false,q);
    const [s,z]=ops[10].output;
    let err=0;
    for(let i=0;i<640;i++){
      const diff=x[i]-(q?(a[i]-z)*s:a[i]);
      err+=diff*diff;
    }
    return err/640;
  }
  data.predict=function(example,mode,progress){
    let sum=0;
    for(let j=0;j<309;j++){
      sum+=patch(example.x.subarray(j*128,j*128+640),data.models[mode],mode==='int8');
      if(progress && j%16===0)progress(j+1);
    }
    return sum/309;
  };
})(globalThis.MACHINEEAR);
