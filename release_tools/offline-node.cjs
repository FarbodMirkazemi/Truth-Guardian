// Application-process egress guard. Installation/build use separate processes.
const net=require('node:net');
const original=net.Socket.prototype.connect;
const local=host=>!host||host==='localhost'||host==='::1'||/^127\.(\d{1,3}\.){2}\d{1,3}$/.test(host);
net.Socket.prototype.connect=function(...args){
 const first=args[0];let options=Array.isArray(first)?first[0]:first;
 let host=typeof options==='object'&&options!==null?options.host:typeof args[1]==='string'?args[1]:undefined;
 if(!local(host))throw new Error('offline_egress_denied');
 return original.apply(this,args);
};
