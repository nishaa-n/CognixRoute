import React,{useEffect,useMemo,useRef,Component} from 'react';
import {createRoot} from 'react-dom/client';
import {Canvas,useFrame,useThree} from '@react-three/fiber';
import * as THREE from 'three';
import {RoundedBoxGeometry} from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import {RoomEnvironment} from 'three/examples/jsm/environments/RoomEnvironment.js';
import {EffectComposer} from 'three/examples/jsm/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/examples/jsm/postprocessing/RenderPass.js';
import {SavePass} from 'three/examples/jsm/postprocessing/SavePass.js';
import {UnrealBloomPass} from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import {OutputPass} from 'three/examples/jsm/postprocessing/OutputPass.js';
import {ShaderPass} from 'three/examples/jsm/postprocessing/ShaderPass.js';

const CYAN='#38cfff',BLUE='#397dff',GOLD='#f7bb62',GREEN='#49e2b1';
const NODES=[
 {label:'Lightweight LLM',at:[-3.3,.1,-2.05],color:CYAN,icon:'stack'},
 {label:'Medium LLM',at:[0,.1,-3.05],color:BLUE,icon:'stack'},
 {label:'Advanced LLM',at:[3.3,.1,-2.05],color:GOLD,icon:'stack'},
 {label:'Verifier LLM',at:[3.5,.1,1.85],color:GREEN,icon:'shield'},
 {label:'Specialized Tools',at:[0,.1,3.15],color:CYAN,icon:'tools'},
 {label:'Knowledge Retriever',at:[-3.5,.1,1.85],color:BLUE,icon:'document'},
];
function roundedShape(w,h,r){
 const s=new THREE.Shape(),x=-w/2,y=-h/2;
 s.moveTo(x+r,y);s.lineTo(x+w-r,y);s.quadraticCurveTo(x+w,y,x+w,y+r);s.lineTo(x+w,y+h-r);s.quadraticCurveTo(x+w,y+h,x+w-r,y+h);s.lineTo(x+r,y+h);s.quadraticCurveTo(x,y+h,x,y+h-r);s.lineTo(x,y+r);s.quadraticCurveTo(x,y,x+r,y);return s;
}
function Outline({width,depth,y,color=CYAN,radius=.16,thickness=.018}){
 const curve=useMemo(()=>new THREE.CatmullRomCurve3(roundedShape(width,depth,radius).getPoints(10).map(p=>new THREE.Vector3(p.x,y,p.y)),true),[width,depth,y,radius]);
 return <mesh><tubeGeometry args={[curve,72,thickness,5,true]}/><meshBasicMaterial color={new THREE.Color(color).multiplyScalar(1.1)} toneMapped={false}/></mesh>;
}
function RoundedLayer({at=[0,0,0],width=3.1,depth=2.25,height=.16,color=CYAN}){
 const geometry=useMemo(()=>new RoundedBoxGeometry(width,height,depth,3,.11),[width,height,depth]);useEffect(()=>()=>geometry.dispose(),[geometry]);
 return <group position={at}><mesh geometry={geometry} castShadow receiveShadow><meshPhysicalMaterial color="#102039" metalness={.82} roughness={.23} clearcoat={.65} clearcoatRoughness={.18}/></mesh><Outline width={width-.035} depth={depth-.035} y={height/2-.015} color={color}/></group>;
}
function LogoSurface(){
 const {gl}=useThree();
 const plate=useMemo(()=>roundedShape(2.84,2.02,.12),[]);
 const map=useMemo(()=>{
  // 2K artwork, no shadow/glow: keep the project network symbol sharp at oblique angles.
  const c=document.createElement('canvas');c.width=2048;c.height=1536;const x=c.getContext('2d');
  x.scale(2,2);
  // Exact path, node positions and palette from public/cognixroute-mark.svg.
  x.save();x.translate(512-20*17,384-20*17);x.scale(17,17);
  x.strokeStyle='#79afff';x.lineWidth=1.8;x.lineCap='round';x.lineJoin='round';
  x.stroke(new Path2D('M31 10 20 6 9 12 5 20l4 8 11 6 11-4M9 12l11 8-11 8m11-8 11-10m-11 10 11 10'));
  x.strokeStyle='#b7d8ff';x.fillStyle='#18315a';x.lineWidth=1.7;
  for(const [cx,cy] of [[31,10],[9,12],[20,20],[9,28],[31,30]]){x.beginPath();x.arc(cx,cy,3,0,Math.PI*2);x.fill();x.stroke();}
  x.restore();
  const t=new THREE.CanvasTexture(c);t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=Math.min(8,gl.capabilities.getMaxAnisotropy());t.minFilter=THREE.LinearMipmapLinearFilter;t.magFilter=THREE.LinearFilter;return t;
 },[gl]);useEffect(()=>()=>map.dispose(),[map]);
 return <group position={[0,.69,0]} rotation={[-Math.PI/2,0,0]}>
  <mesh position={[0,0,-.008]}><shapeGeometry args={[plate]}/><meshBasicMaterial color="#050b14" toneMapped={false}/></mesh>
  {/* Align the centered logo with camera-right while keeping it on the lid. */}
  <mesh rotation={[0,0,Math.atan2(6.5,12)]}><planeGeometry args={[2.85,1.9]}/><meshBasicMaterial map={map} transparent depthWrite={false} toneMapped={false}/></mesh>
 </group>;
}
function Halo({position=[0,0,0],scale=1,color=CYAN}){
 const map=useMemo(()=>{
  const c=document.createElement('canvas');c.width=c.height=128;const x=c.getContext('2d'),g=x.createRadialGradient(64,64,4,64,64,64);
  g.addColorStop(0,'rgba(255,255,255,.5)');g.addColorStop(.35,'rgba(255,255,255,.15)');g.addColorStop(1,'rgba(255,255,255,0)');x.fillStyle=g;x.fillRect(0,0,128,128);return new THREE.CanvasTexture(c);
 },[]);useEffect(()=>()=>map.dispose(),[map]);
 return <mesh position={position} rotation={[-Math.PI/2,0,0]}><planeGeometry args={[scale,scale]}/><meshBasicMaterial map={map} color={color} transparent opacity={.22} depthWrite={false} blending={THREE.AdditiveBlending} toneMapped={false}/></mesh>;
}
function CentralProcessor(){
 const ref=useRef(),light=useRef();useFrame(({clock})=>{ref.current.position.y=.16+Math.sin(clock.elapsedTime*.7)*.055;if(light.current)light.current.intensity=1.2+Math.sin(clock.elapsedTime*1.4)*.25;});
 return <group ref={ref} position={[0,.16,0]}>
  <RoundedLayer at={[0,-.23,0]} width={3.4} depth={2.5} height={.22} color={BLUE}/>
  <RoundedLayer at={[0,0,0]} width={3.25} depth={2.38} height={.19}/>
  <RoundedLayer at={[0,.22,0]} width={3.12} depth={2.3} height={.17}/>
  <RoundedLayer at={[0,.48,0]} width={3.05} depth={2.24} height={.36}/>
  <LogoSurface/><Halo position={[0,-.42,0]} scale={5.4}/><pointLight ref={light} position={[0,.4,0]} color={CYAN} intensity={1.2} distance={5}/>
 </group>;
}
function Stroke({points,color=CYAN,radius=.02}){
 const curve=useMemo(()=>new THREE.CatmullRomCurve3(points.map(p=>new THREE.Vector3(...p))),[points]);
 return <mesh><tubeGeometry args={[curve,16,radius,5,false]}/><meshBasicMaterial color={new THREE.Color(color).multiplyScalar(1.05)} toneMapped={false}/></mesh>;
}
function ComponentIcon({kind,color}){
 if(kind==='stack')return <group position={[0,.5,-.05]} rotation={[0,.25,0]}>{[0,1,2].map(i=><RoundedLayer key={i} at={[0,i*.1,0]} width={.55} depth={.4} height={.055} color={color}/>)}</group>;
 const documentOutline=[[-.24,.06,0],[-.24,.62,0],[.1,.62,0],[.26,.46,0],[.26,.06,0],[-.24,.06,0]];
 const shield=[[-.3,.5,0],[0,.66,0],[.3,.5,0],[.22,.15,0],[0,-.04,0],[-.22,.15,0],[-.3,.5,0]];
 return <group position={[0,.38,0]} rotation={[0,.45,0]}>
  {kind==='document'&&<><Stroke points={documentOutline} color={color}/>{[.19,.31,.43].map(y=><Stroke key={y} points={[[-.13,y,.02],[.14,y,.02]]} color={color} radius={.014}/>)}</>}
  {kind==='shield'&&<><Stroke points={shield} color={color}/><Stroke points={[[-.14,.31,.03],[-.03,.2,.03],[.17,.43,.03]]} color={color} radius={.027}/></>}
  {kind==='tools'&&<><Stroke points={[[-.3,.06,0],[.12,.48,0],[.1,.64,0],[.3,.57,0],[.35,.39,0],[.17,.4,0],[-.3,-.04,0]]} color={color} radius={.027}/><Stroke points={[[.3,.03,.05],[-.26,.58,.05]]} color={color} radius={.033}/></>}
  {kind==='camera'&&<Stroke points={[[-.32,.12,0],[-.32,.5,0],[.3,.5,0],[.3,.12,0],[-.32,.12,0]]} color={color}/>}
 </group>;
}
function Platform({node,index}){
 const ref=useRef(),ring=useRef();
 useFrame(({clock})=>{ref.current.position.y=node.at[1]+Math.sin(clock.elapsedTime*.8+index)*.035;ring.current.material.color.set(node.color).multiplyScalar(.8+Math.max(0,Math.sin(clock.elapsedTime*1.1-index))*.4);});
 return <group ref={ref} position={node.at}>
  <mesh position={[0,-.06,0]} receiveShadow castShadow><cylinderGeometry args={[.91,.98,.18,48]}/><meshPhysicalMaterial color="#10243d" metalness={.85} roughness={.25} clearcoat={.5}/></mesh>
  <mesh position={[0,.08,0]} castShadow><cylinderGeometry args={[.83,.9,.13,48]}/><meshPhysicalMaterial color="#143754" metalness={.75} roughness={.2} clearcoat={.7}/></mesh>
  <mesh ref={ring} position={[0,.16,0]} rotation={[-Math.PI/2,0,0]}><torusGeometry args={[.84,.018,6,56]}/><meshBasicMaterial color={node.color} toneMapped={false}/></mesh>
  <mesh position={[0,.17,0]}><cylinderGeometry args={[.74,.74,.025,48]}/><meshStandardMaterial color="#173651" metalness={.6} roughness={.3}/></mesh>
  <Halo position={[0,-.18,0]} scale={2.75} color={node.color}/><ComponentIcon kind={node.icon} color={node.color}/>
 </group>;
}
function Pathway({node,index}){
 const core=useRef();const curve=useMemo(()=>new THREE.CatmullRomCurve3([new THREE.Vector3(0,.08,0),new THREE.Vector3(node.at[0]*.45,.06,node.at[2]*.64),new THREE.Vector3(node.at[0]*.83,.09,node.at[2]*.93),new THREE.Vector3(node.at[0],.12,node.at[2])]),[node]);
 useFrame(({clock})=>{core.current.material.color.set(node.color).multiplyScalar(1+Math.max(0,Math.sin(clock.elapsedTime*1.1-index))*.25);});
 return <group><mesh><tubeGeometry args={[curve,36,.065,6,false]}/><meshBasicMaterial color={node.color} transparent opacity={.06} depthWrite={false} blending={THREE.AdditiveBlending}/></mesh><mesh ref={core}><tubeGeometry args={[curve,36,.025,6,false]}/><meshBasicMaterial color={node.color} toneMapped={false}/></mesh></group>;
}
function Signals({nodes}){
 const ref=useRef(),object=useMemo(()=>new THREE.Object3D(),[]);
 const curves=useMemo(()=>nodes.map(node=>new THREE.CatmullRomCurve3([new THREE.Vector3(0,.08,0),new THREE.Vector3(node.at[0]*.45,.06,node.at[2]*.64),new THREE.Vector3(node.at[0]*.83,.09,node.at[2]*.93),new THREE.Vector3(node.at[0],.12,node.at[2])])),[nodes]);
 useEffect(()=>{nodes.forEach((n,j)=>{for(let k=0;k<4;k++)ref.current.setColorAt(j*4+k,new THREE.Color(n.color).multiplyScalar(1.1));});},[nodes]);
 useFrame(({clock})=>{nodes.forEach((n,j)=>{for(let k=0;k<4;k++){const t=(clock.elapsedTime*.14+j*.11-k*.032+1)%1;object.position.copy(curves[j].getPointAt(t));object.scale.setScalar(k===0?.075:.045-k*.006);object.updateMatrix();ref.current.setMatrixAt(j*4+k,object.matrix);}});ref.current.instanceMatrix.needsUpdate=true;});
 return <instancedMesh ref={ref} args={[null,null,nodes.length*4]} frustumCulled={false}><sphereGeometry args={[1,8,6]}/><meshBasicMaterial color="white" toneMapped={false}/></instancedMesh>;
}
function Chart({color=CYAN,offset=0}){
 const ref=useRef();const positions=useMemo(()=>new Float32Array(35*3),[]);
 useFrame(({clock})=>{for(let i=0;i<35;i++){positions[i*3]=-.95+i/34*1.9;positions[i*3+1]=-.24+Math.sin(i*.24+clock.elapsedTime*.5+offset)*.12+i*.007;positions[i*3+2]=.035;}ref.current.attributes.position.needsUpdate=true;});
 return <line><bufferGeometry ref={ref}><bufferAttribute attach="attributes-position" args={[positions,3]}/></bufferGeometry><lineBasicMaterial color={new THREE.Color(color).multiplyScalar(1.05)} toneMapped={false}/></line>;
}
function Dashboard({position,kind,color=CYAN,rotation=0}){
 const ring=useRef(),network=useRef();
 const shape=useMemo(()=>roundedShape(2.55,1.6,.14),[]),curve=useMemo(()=>new THREE.CatmullRomCurve3(shape.getPoints(10).map(p=>new THREE.Vector3(p.x,p.y,.02)),true),[shape]);
 const dots=[[-.7,-.13],[-.3,.18],[.05,-.2],[.45,.14],[.8,-.12],[.02,.35]];
 useFrame(({clock})=>{if(ring.current)ring.current.rotation.z=clock.elapsedTime*.25;if(network.current)network.current.rotation.z=Math.sin(clock.elapsedTime*.35)*.06;});
 return <group position={position} rotation={[0,rotation,0]}>
  <mesh><shapeGeometry args={[shape]}/><meshPhysicalMaterial color="#154363" transparent opacity={.22} metalness={.25} roughness={.12} clearcoat={1} side={THREE.DoubleSide} depthWrite={false}/></mesh>
  <mesh><tubeGeometry args={[curve,64,.012,5,true]}/><meshBasicMaterial color={color} transparent opacity={.45} toneMapped={false}/></mesh>
  {kind==='chart'&&<><Chart/><Chart color={GOLD} offset={2.3}/>{[-.4,0,.35].map(y=><Stroke key={y} points={[[-1.05,y,0],[1.05,y,0]]} color="#1b4d69" radius={.003}/>)}</>}
  {kind==='network'&&<group ref={network}>{[[0,1],[1,2],[2,3],[3,4],[1,5],[2,5],[4,5],[0,2]].map(([a,b],i)=><Stroke key={i} points={[[dots[a][0],dots[a][1]-.1,.03],[dots[b][0],dots[b][1]-.1,.03]]} color={i%3===0?GOLD:CYAN} radius={.009}/>)}{dots.map(([x,y],i)=><mesh key={i} position={[x,y-.1,.04]}><sphereGeometry args={[.055,8,6]}/><meshBasicMaterial color={i%3===0?GOLD:CYAN} toneMapped={false}/></mesh>)}</group>}
  {kind==='dial'&&<><group ref={ring} position={[-.55,-.14,.03]}><mesh><torusGeometry args={[.31,.045,7,40,Math.PI*1.45]}/><meshBasicMaterial color={GREEN} toneMapped={false}/></mesh><mesh rotation={[0,0,Math.PI*1.55]}><torusGeometry args={[.31,.045,7,20,Math.PI*.35]}/><meshBasicMaterial color={BLUE} toneMapped={false}/></mesh></group>{[0,1,2].map(i=><group key={i} position={[.15+i*.27,-.25,.04]}><mesh position={[-.045,0,0]}><planeGeometry args={[.07,.23+i*.08]}/><meshBasicMaterial color={CYAN}/></mesh><mesh position={[.045,-.04,0]}><planeGeometry args={[.07,.15+i*.07]}/><meshBasicMaterial color={GOLD}/></mesh></group>)}</>}
 </group>;
}
function Floor(){return <group><mesh rotation={[-Math.PI/2,0,0]} position={[0,-.35,0]} receiveShadow><circleGeometry args={[5.8,64]}/><meshStandardMaterial color="#0c2138" metalness={.72} roughness={.3} transparent opacity={.35}/></mesh><Halo position={[0,-.33,0]} scale={12} color={BLUE}/></group>;}
function Environment(){
 const {scene,gl}=useThree();useEffect(()=>{const generator=new THREE.PMREMGenerator(gl),room=new RoomEnvironment(),map=generator.fromScene(room,.04);scene.environment=map.texture;scene.environmentIntensity=.5;room.dispose();generator.dispose();return()=>{scene.environment=null;map.dispose();};},[scene,gl]);return null;
}
function World({mouse,liveCameraEnabled}){
 const ref=useRef(),architecture=useRef();const {size,camera}=useThree();
 useEffect(()=>{
  // Fit the projected geometry, including all movement extremes, then center it.
  // A symmetric zoom alone can leave off-center holographic panels outside the canvas.
  camera.position.set(6.5,8.5,12);camera.lookAt(0,.8,0);camera.updateMatrixWorld();
  const p=new THREE.Vector3();let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
  const rotation=ref.current.rotation.clone();
  for(const yaw of [-.03,.03])for(const tilt of [-.0125,.0125]){
   ref.current.rotation.set(tilt,yaw,0);ref.current.updateMatrixWorld(true);
   architecture.current.traverse(object=>{if(!object.geometry||object.isInstancedMesh)return;object.geometry.computeBoundingBox();const box=object.geometry.boundingBox;if(!box)return;
    for(const x of [box.min.x,box.max.x])for(const y of [box.min.y-.12,box.max.y+.12])for(const z of [box.min.z,box.max.z]){p.set(x,y,z).applyMatrix4(object.matrixWorld).applyMatrix4(camera.matrixWorldInverse);x0=Math.min(x0,p.x);x1=Math.max(x1,p.x);y0=Math.min(y0,p.y);y1=Math.max(y1,p.y);}});
  }
  ref.current.rotation.copy(rotation);ref.current.updateMatrixWorld(true);
  const centerX=(x0+x1)/2,centerY=(y0+y1)/2;
  camera.position.addScaledVector(new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,0),centerX).addScaledVector(new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,1),centerY);
  camera.zoom=Math.min(size.width/((x1-x0)*1.16),size.height/((y1-y0)*1.18));camera.updateMatrixWorld();camera.updateProjectionMatrix();
 },[size.width,size.height,camera]);
 useFrame(()=>{ref.current.rotation.y+=(mouse.x*.06-ref.current.rotation.y)*.035;ref.current.rotation.x+=(mouse.y*.025-ref.current.rotation.x)*.035;});
 const nodes=useMemo(()=>liveCameraEnabled?[...NODES,{label:'Live Camera',at:[-4.5,.1,0],color:GREEN,icon:'camera'}]:NODES,[liveCameraEnabled]);
 return <group ref={ref}><Floor/><group ref={architecture}><CentralProcessor/>{nodes.map((node,index)=><React.Fragment key={node.label}><Platform node={node} index={index}/><Pathway node={node} index={index}/></React.Fragment>)}<Signals nodes={nodes}/><Dashboard position={[-3.45,2.05,-2.8]} rotation={.1} kind="chart"/><Dashboard position={[0,2.65,-3.75]} kind="network" color={BLUE}/><Dashboard position={[3.45,2.05,-2.8]} rotation={-.1} kind="dial" color={GREEN}/></group></group>;
}
function Glow(){
 const {gl,scene,camera,size}=useThree();
 const pipeline=useMemo(()=>{
  const composer=new EffectComposer(gl),render=new RenderPass(scene,camera);render.clearAlpha=0;
  const save=new SavePass(),bloom=new UnrealBloomPass(new THREE.Vector2(1,1),.22,.3,1.15),output=new OutputPass();
  const alpha=new ShaderPass({uniforms:{tDiffuse:{value:null},baseTexture:{value:null}},vertexShader:'varying vec2 vUv; void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'uniform sampler2D tDiffuse;uniform sampler2D baseTexture;varying vec2 vUv;void main(){vec4 c=texture2D(tDiffuse,vUv);float base=texture2D(baseTexture,vUv).a;float glow=max(max(c.r,c.g),c.b);float a=max(base,clamp(glow*.75,0.,1.));gl_FragColor=vec4(c.rgb,a);}'});
  alpha.uniforms.baseTexture.value=save.renderTarget.texture;
  composer.addPass(render);composer.addPass(save);composer.addPass(bloom);composer.addPass(output);composer.addPass(alpha);return {composer,passes:[render,save,bloom,output,alpha]};
 },[gl,scene,camera]);
 useEffect(()=>{pipeline.composer.setSize(size.width,size.height);},[pipeline,size.width,size.height]);
 useEffect(()=>()=>{pipeline.passes.forEach(p=>p.dispose?.());pipeline.composer.dispose();},[pipeline]);
 useFrame(()=>pipeline.composer.render(),1);return null;
}
function Driver({paused}){
 const advance=useThree(s=>s.advance),gl=useThree(s=>s.gl),size=useThree(s=>s.size),elapsed=useRef(0),frames=useRef(0);
 useEffect(()=>{let id,last=0;advance(elapsed.current);if(paused){const redraw=requestAnimationFrame(()=>advance(elapsed.current));return()=>cancelAnimationFrame(redraw);}
 const tick=now=>{if(now-last>=1000/30){elapsed.current+=last?Math.min((now-last)/1000,.05):0;last=now;advance(elapsed.current);frames.current++;if(frames.current%15===0)gl.domElement.dataset.sceneFrame=String(frames.current);}id=requestAnimationFrame(tick);};id=requestAnimationFrame(tick);return()=>cancelAnimationFrame(id);
 },[paused,advance,gl,size.width,size.height]);return null;
}
class Boundary extends Component{state={failed:false};static getDerivedStateFromError(){return {failed:true};}componentDidCatch(){this.props.onFailure();}render(){return this.state.failed?null:this.props.children;}}
function App({mouse,paused,liveCameraEnabled,onFailure}){
 return <Boundary onFailure={onFailure}><Canvas orthographic shadows={THREE.PCFSoftShadowMap} frameloop="never" dpr={[1,1.2]} camera={{position:[6.5,8.5,12],near:.1,far:60,zoom:40}} gl={{alpha:true,antialias:true,powerPreference:'low-power'}} onCreated={({gl})=>{gl.setClearColor(0,0);gl.domElement.setAttribute('aria-hidden','true');}} fallback={null}><ambientLight intensity={.4}/><directionalLight castShadow position={[1,8,5]} intensity={2.3} shadow-mapSize={[512,512]} shadow-camera-left={-7} shadow-camera-right={7} shadow-camera-top={7} shadow-camera-bottom={-7} shadow-bias={-.001}/><pointLight position={[-4,3,3]} color={BLUE} intensity={4} distance={12}/><Environment/><World mouse={mouse} liveCameraEnabled={liveCameraEnabled}/><Glow/><Driver paused={paused}/></Canvas></Boundary>;
}
// Conceptual public-only renderer. No authentication, inference or telemetry imports.
export function mountScene(element,{paused=false,liveCameraEnabled=false,onFailure=()=>{}}={}){
 const root=createRoot(element),mouse={x:0,y:0};let stopped=paused;
 const move=e=>{const b=element.getBoundingClientRect();mouse.x=(e.clientX-b.left)/b.width-.5;mouse.y=(e.clientY-b.top)/b.height-.5;};
 const lost=e=>{e.preventDefault();onFailure();};element.addEventListener('pointermove',move);element.addEventListener('webglcontextlost',lost,true);
 const render=()=>root.render(<App mouse={mouse} paused={stopped} liveCameraEnabled={liveCameraEnabled} onFailure={onFailure}/>);render();
 return {setPaused(value){stopped=value;render();},dispose(){element.removeEventListener('pointermove',move);element.removeEventListener('webglcontextlost',lost,true);root.unmount();}};
}
