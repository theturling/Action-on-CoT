/* Render using the official Excalidraw scene converter and SVG exporter. */
const esbuild=require('esbuild'),fs=require('fs'),path=require('path')
const {chromium}=require('playwright')
const OUT=path.resolve(__dirname,'../../docs/figures')
const W=1760,H=1000
const ink='#162B45', muted='#4F6680', faint='#CBD8E4', paper='#F5F8FC'
const B='#215AAB', L='#EAF2FF', G='#077B70', M='#E0F6F0', O='#B55418', Y='#FFF1DD', V='#6948A8', P='#F2EDFF'
let E=[],group=''
function put(o){E.push({strokeColor:ink,strokeWidth:1.8,roughness:0,fillStyle:'solid',groupIds:group?[group]:[],...o})}
function rect(x,y,w,h,fill='transparent',stroke='transparent',r=0,dash=false){put({type:'rectangle',x,y,width:w,height:h,strokeColor:stroke,backgroundColor:fill,roundness:r?{type:3,value:r}:null,strokeStyle:dash?'dashed':'solid'})}
function txt(x,y,s,size=22,c=ink,center=false){put({type:'text',x,y,text:s,fontFamily:2,fontSize:size,strokeColor:c,center})}
function mid(x,y,s,size,c){txt(x,y,s,size,c,true)}
function wire(pts,c=muted,arrow=true,dash=false,sw=2.5){const [x,y]=pts[0];put({type:arrow?'arrow':'line',x,y,points:pts.map(([a,b])=>[a-x,b-y]),strokeColor:c,strokeWidth:sw,strokeStyle:dash?'dashed':'solid',endArrowhead:arrow?'arrow':null,startArrowhead:null,roundness:null})}
function ar(x,y,xx,yy,c=muted,dash=false){wire([[x,y],[xx,yy]],c,true,dash)}
function line(x,y,xx,yy,c=faint,sw=1.6){wire([[x,y],[xx,yy]],c,false,false,sw)}
function pack(id,fn){group=id;fn();group=''}
function tag(x,y,w,s,c,fill){rect(x,y,w,36,fill,'transparent',6);mid(x+w/2,y+6,s,19,c)}
function base(no,title,caption,foot){
 E=[]
 rect(0,0,W,H,'#FFFFFF')
 rect(0,0,14,H,ink)
 txt(58,37,'ACTION-ON-CoT     /     UNITREE G1',21,B)
 txt(58,77,title,41,ink)
 txt(1337,42,'RESEARCH  PROTOTYPE',21,muted)
 rect(1610,33,95,50,ink,'transparent',6)
 mid(1657,43,'0'+no,27,'#FFFFFF')
 txt(58,138,caption,22,muted)
 line(58,186,1704,186)
 line(58,912,1704,912)
 txt(58,941,foot,21,muted)
}
function panel(id,x,y,w,h,a,b,c,fill,dash=false){pack(id,()=>{rect(x,y,w,h,fill,c,10,dash);mid(x+w/2,y+h/2-34,a,25,c);mid(x+w/2,y+h/2+6,b,19,ink)})}
function band(x,y,n,title,c=muted){txt(x,y,n,19,c);txt(x+43,y-4,title,23,ink)}
function model(){
 base(1,'模型架构   /   语言与动作共享一个因果序列','当前观测进入同一主干。一个动作事件一次给出未来 400 ms 的意图，文字可在动作后继续生成。','训练时仅回写已生成或示范的完整事件。回放用录制观测预测动作。仿真状态只反馈给运控器。')
 band(59,219,'A','观测与编码',B);band(640,219,'B','主干',V);band(1080,219,'C','事件生成与回写',G)
 for(const [i,lab,sub,enc,desc] of [[0,'用户指令','“将盒子放到茶几”','文本编码','Qwen4 BPE'],[1,'头部 RGB','第一视角 · 可选外视角','视觉编码','ViT  ·  12 tokens¹'],[2,'本体历史','200 ms  ·  10 × 76','本体编码','因果卷积 → 4 tokens']]){
  let y=274+i*147
  panel('input'+i,58,y,234,108,lab,sub,B,L);ar(299,y+54,336,y+54,B)
  panel('enc'+i,343,y,238,108,enc,desc,B,'#FFFFFF')
  ar(589,y+54,630,y+54,B)
 }
 pack('transformer',()=>{
  rect(641,274,376,402,P,V,14)
  mid(829,309,'Qwen4 MoE',34,V)
  mid(829,362,'目标权重   35B-A3B',22,ink)
  mid(829,397,'已测配置   32.25M 随机初始化',19,muted)
  for(let i=0;i<3;i++){
   rect(671,459+i*52,316,40,'#FFFFFF','#C2B3E2',5)
   mid(829,466+i*52,['输入向量 + PLE 词元 ID','线性注意力与稀疏注意力','共享隐藏状态  hₜ'][i],20,V)
  }
  mid(829,628,'单向因果掩码',20,muted)
 })
 wire([[1024,474],[1049,474],[1049,328],[1074,328]],G)
 wire([[1049,474],[1049,525],[1074,525]],G)
 panel('text',1082,274,257,108,'语言头','词表分布  p(w | hₜ)',G,M)
 panel('action',1082,462,257,126,'动作头','一次并行投影',G,M)
 ar(1348,328,1394,328,G)
 ar(1348,525,1394,525,G)
 panel('token',1401,274,303,108,'普通文本','输出词元  wₜ',G,'#FFFFFF')
 pack('payload',()=>{
  rect(1401,425,303,194,'#FFFFFF',G,12)
  mid(1552,447,'<action> z </action>',24,G)
  tag(1421,501,262,'连续    64 维',G,M)
  tag(1421,552,262,'离散    16 组 × 128 类',G,M)
 })
 wire([[1552,389],[1724,389],[1724,661],[1043,661],[1043,630],[1024,630]],V)
 line(1552,626,1552,661,V,2.5)
 rect(1100,642,353,38,'#FFFFFF')
 mid(1276,647,'词嵌入或动作向量写回序列',20,V)
 ar(1552,668,1552,746,O)
 band(59,700,'D','局部解码与执行接口',O)
 panel('decode',1371,754,333,113,'动作解码','20 × 47  ·  Δ身体 + 手命令',O,Y)
 panel('ref',947,754,359,113,'参考轨迹队列','版本检查  ·  只替换未执行段',O,Y)
 panel('mm',487,754,397,113,'冻结 MorphMimic','身体 FK  ·  10 帧前瞻  ·  50 Hz',O,Y)
 panel('sim',58,754,366,113,'G1 仿真','身体跟踪  ·  手部独立评测',O,'#FFFFFF')
 for(const x of [1363,939,479])ar(x,810,x-48,810,O)
 txt(58,878,'¹  原型以 128 × 96 单帧分块。手命令不会送入 MorphMimic。',17,muted)
 return E
}
function pipeline(){
 base(2,'训练流程   /   从公开轨迹构建动作监督','先按 episode 切分，所有归一化、主成分与码本仅在训练集拟合。虚线表示尚待接入的阶段。','训练主体只监督语言和动作。仿真结果、违规、接触标签用于筛选与评分，不把未来视频、状态或执行回执作为预测头。')
 band(58,222,'A','数据构建',B)
 let rows=[['Unitree WBT','洗碗机  +  抽屉取盒','头部视频、实测姿态、手命令'],['按轨迹切分','173 条  ·  36,144 窗口','训练 141   /   验证 16   /   测试 16'],['训练集拟合','PCA 64  /  PQ 16 × 128','窗口内未来 20 拍仅作标签'],['多模态配对','40 条  ·  7,736 窗口','训练 6,423   /   验证 652   /   测试 661']]
 rows.forEach(([a,b,d],i)=>{
  const x=58+i*420
  pack('stage'+i,()=>{
   rect(x,268,386,158,L,'#B0CAEE',10)
   txt(x+22,286,'0'+(i+1),20,B);txt(x+71,281,a,26,B)
   txt(x+22,333,b,23,ink);txt(x+22,377,d,18,muted)
  })
  if(i!==3)ar(x+390,346,x+414,346,B)
 })
 band(58,469,'B','一个训练样本',V)
 pack('timeline',()=>{
  rect(58,518,846,330,paper,faint,10)
  txt(85,539,'仅使用已到达的观测',22,B);txt(454,539,'动作监督',22,G)
  line(101,622,856,622,ink,2)
  for(let i=0;i<10;i++){let x=100+29*i;rect(x,586,22,26,[0,2,5,7].includes(i)?'#FFFFFF':B,B,3)}
  for(let i=0;i<20;i++)rect(438+i*21,586,15,26,G,G,2)
  line(410,567,410,674,V,2.5)
  txt(90,642,'−200 ms',18,muted);txt(389,642,'t = 0',18,V);txt(787,642,'+400 ms',18,muted)
  line(87,691,874,691)
  txt(87,715,'输入',20,B);txt(168,715,'指令   +   RGB   +   4 个本体向量',21,ink)
  txt(87,760,'输出',20,G);txt(168,760,'<action> z </action>   →   cup / box   →   EOS',21,ink)
  txt(87,806,'空格表示没有读数的时间槽。两个物体词用于测试文本通路。',18,muted)
 })
 band(958,469,'C','训练与验收',G)
 let y=517
 for(const [i,lab,desc,c,bg] of [[0,'表示学习','重建误差   +   冻结跟踪器回放',G,M],[1,'监督微调','动作 Huber 或 CE   +   事件与文本 CE',G,M],[2,'轨迹筛选','任务完成、纠错、停止   →   拒绝采样',O,Y],[3,'在线后训练','同初态多条 rollout   →   RLOO 更新',O,Y]]){
  pack('train'+i,()=>{
   rect(958,y,746,68,bg,c,8,i>1)
   txt(982,y+20,lab,22,c);txt(1163,y+21,desc,20,ink)
  })
  if(i<3)ar(1331,y+70,1331,y+83,c,i>0)
  y+=87
 }
 return E
}
function system(){
 base(3,'项目全景   /   离线学习与在线执行','数据教师只参与离线构建。全双工原型按独立时钟接收观测、生成事件和读取控制参考。虚线为规划中的连接。','已测时间条件为固定模拟延迟。完整 Qwen4 权重的端到端延迟、真实抓取成功率与硬件保护仍需独立测试。')
 band(58,222,'A','离线数据与学习',B)
 band(950,222,'B','在线执行与反馈',G)
 line(900,218,900,883)
 panel('wbt',58,276,357,105,'真实 G1 数据','Unitree WBT  ·  Inspire 手',B,L)
 panel('teacher',470,276,368,105,'教师候选','Kimodo 身体  +  TouchWAM 腕手',V,P,true)
 ar(235,390,235,436,B);ar(654,390,654,436,V,true)
 panel('labels',58,445,780,111,'按时间戳与来源构建数据集','因果本体窗口    /    视觉对齐    /    动作编码    /    质量掩码',B,L)
 ar(446,562,446,610,B)
 panel('training',58,618,780,111,'训练与对照实验','小模型输入消融    /    Qwen4 MoE 接口    /    动作码回放',B,L)
 panel('future',58,787,780,94,'结果验证器与后训练','任务成功  ·  误抓恢复  ·  越界与停止  ·  指令更改',O,Y,true)
 ar(446,781,446,735,O,true)
 panel('inputs',953,276,653,105,'观测与用户指令','摄像头  +  本体采样  +  随时改口或中止',G,M)
 ar(1280,388,1280,433,G)
 panel('brain',953,440,653,109,'异步推理','只保留最新等待帧   ·   文本与动作共用主干',G,M)
 wire([[844,673],[900,673],[900,494],[947,494]],B)
 ar(1280,557,1280,602,G)
 panel('queue',953,609,653,112,'动作队列与中断','400 ms 意图    /    版本隔离    /    过期拒绝',G,M)
 ar(1280,728,1280,772,G)
 panel('sim',953,779,653,108,'G1 身体回放','MorphMimic  +  MuJoCo    ·    50 Hz 身体跟踪',O,Y)
 wire([[1613,834],[1682,834],[1682,328],[1613,328]],G,true)
 rect(1630,519,98,74,'#FFFFFF')
 mid(1680,524,'新观测',20,G);mid(1680,554,'返回',19,G)
 ar(946,835,844,835,O,true)
 return E
}
async function main(){
 const {outputFiles}=await esbuild.build({stdin:{contents:"import {convertToExcalidrawElements,exportToSvg,serializeAsJSON,restore} from '@excalidraw/excalidraw';window.exc={convertToExcalidrawElements,exportToSvg,serializeAsJSON,restore}",resolveDir:__dirname},write:false,bundle:true,define:{'process.env.NODE_ENV':'"production"','import.meta.env':'{}'},loader:{'.woff2':'dataurl','.css':'empty'}})
 const browser=await chromium.launch({executablePath:process.env.CHROME_BIN||undefined})
 try{
  const page=await browser.newPage({viewport:{width:W,height:H},deviceScaleFactor:1})
  await page.setContent('<html><body style="margin:0"></body></html>')
  await page.addScriptTag({content:outputFiles[0].text})
  for(let [name,scene] of [['model',model()],['training',pipeline()],['project',system()]]){
   let {json,svg,n}=await page.evaluate(async ({scene,W,H})=>{
    const {convertToExcalidrawElements:convert,serializeAsJSON:serialize,exportToSvg,restore}=window.exc
    const centers=scene.map(e=>e.center)
    scene.forEach(e=>delete e.center)
    const els=convert(scene)
    els.forEach((e,i)=>{if(centers[i])e.x-=e.width/2})
    const state={viewBackgroundColor:'#FFFFFF',exportBackground:true,exportWithDarkMode:false}
    const payload=JSON.parse(serialize(els,state,{},'local'))
    payload.source='https://excalidraw.com'
    const json=JSON.stringify(payload,null,2)
    const verified=restore(JSON.parse(json),null,null).elements
    if(verified.length!==els.length)throw Error('restore changed scene size')
    const svg=await exportToSvg({elements:verified,appState:state,files:{},exportPadding:0,skipInliningFonts:true})
    svg.setAttribute('width',W);svg.setAttribute('height',H)
    document.body.innerHTML='';document.body.appendChild(svg)
    await document.fonts.ready
    return {json,svg:new XMLSerializer().serializeToString(svg),n:els.length}
   },{scene,W,H})
   fs.writeFileSync(path.join(OUT,name+'.excalidraw'),json)
   fs.writeFileSync(path.join(OUT,name+'.svg'),svg)
   await page.screenshot({path:path.join(OUT,name+'.png')})
   console.log(name,n)
  }
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
