importScripts('tf.min.js','wasm.js');
let network,meta,buffer;
async function setup(){
 tf.wasm.setThreadsCount(1);tf.wasm.setWasmPaths(new URL('./',self.location.href).href);
 if(!await tf.setBackend('wasm'))throw Error('WASM');
 network=await tf.loadLayersModel(new URL('model.json',self.location.href).href);
}
async function loadPets(){
 if(buffer)return;
 meta=await (await fetch('pet.json')).json();
 const bytes=new Uint8Array(meta.size);
 let offset=0;
 for(let i=0;i<meta.parts;i++){
 const r=await fetch('pet'+i+'.bin');if(!r.ok)throw Error('weights');
 const a=new Uint8Array(await r.arrayBuffer());bytes.set(a,offset);offset+=a.length;
 postMessage({progress:Math.round(100*offset/bytes.length)})
 }
 if(offset!==meta.size)throw Error('incomplete');
 buffer=bytes.buffer
}
function weight(key){
 const [start,shape,type]=meta.tensors[key],n=shape.reduce((x,y)=>x*y,1);
 if(type==='f')return tf.tensor(new Float32Array(buffer,start,n),shape);
 const scales=new Float32Array(buffer,start,n/768),bits=new Int8Array(buffer,start+n/192,n),out=new Float32Array(n);
 for(let j=0;j<bits.length;j++){out[j]=bits[j]*scales[Math.floor(j/768)]}
 return tf.tensor(out,shape)
}
function dense(x,key){const w=weight(key+'.weight');return tf.conv2d(x.reshape([1,1,x.shape[0],x.shape[1]]),w.transpose().reshape([1,1,w.shape[1],w.shape[0]]),1,'valid').reshape([x.shape[0],w.shape[0]]).add(weight(key+'.bias'))}
function norm(x,key){
 const mu=x.mean(1,true),y=x.sub(mu);
 return y.mul(y.square().mean(1,true).add(1e-12).rsqrt()).mul(weight(key+'.weight')).add(weight(key+'.bias'))
}
function runPets(input){
 let x=tf.tidy(()=>{
 const w=weight('vit.embeddings.patch_embeddings.projection.weight').transpose([2,3,1,0]);
 const p=tf.conv2d(input,w,16,'valid').reshape([196,768]).add(weight('vit.embeddings.patch_embeddings.projection.bias'));
 return tf.concat([weight('vit.embeddings.cls_token').reshape([1,768]),p]).add(weight('vit.embeddings.position_embeddings').reshape([197,768]))
 });
 try{
 for(let l=0;l<12;l++){
 const k='vit.encoder.layer.'+l+'.';
 const y=tf.tidy(()=>{
 const z=norm(x,k+'layernorm_before');
 const heads=name=>dense(z,k+'attention.attention.'+name).reshape([197,12,64]).transpose([1,0,2]);
 const a=tf.softmax(tf.matMul(heads('query'),heads('key'),false,true).mul(.125));
 const context=tf.matMul(a,heads('value')).transpose([1,0,2]).reshape([197,768]);
 const t=x.add(dense(context,k+'attention.output.dense'));
 const v=dense(norm(t,k+'layernorm_after'),k+'intermediate.dense');
 const gelu=v.mul(.5).mul(tf.erf(v.mul(Math.SQRT1_2)).add(1));
 return t.add(dense(gelu,k+'output.dense'))
 });
 x.dispose();x=y
 }
 return tf.tidy(()=>Array.from(tf.softmax(dense(norm(x.slice([0,0],[1,768]),'vit.layernorm'),'classifier')).dataSync()))
 }finally{x.dispose()}
}
onmessage=async({data})=>{
 let input;
 try{
 if(!network)await setup();
 input=tf.tidy(()=>tf.tensor3d(data.pixels,[224,224,4],'int32').slice([0,0,0],[224,224,3]).toFloat().div(127.5).sub(1).expandDims());
 const general=tf.tidy(()=>Array.from(network.predict(input).dataSync()));
 const top=general.indexOf(Math.max(...general));
 const petMass=general.slice(151,269).concat(general.slice(281,286)).reduce((a,b)=>a+b,0);
 const check=petMass>.035||top>=151&&top<=299||top>=330&&top<=338;
 let pets=null,failed=false;
 if(check)try{await loadPets();pets=runPets(input)}catch(e){failed=true;console.warn(String(e))}
 postMessage({general,pets,failed})
 }catch(e){postMessage({error:String(e)})}finally{input?.dispose()}
};


