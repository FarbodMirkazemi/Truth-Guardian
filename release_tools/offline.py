"""Process-local offline guard; no firewall, adapter or machine settings changed."""
import ipaddress,json,os,sys,time
from pathlib import Path
def local(host):
    if host is None or host in ('localhost','',b'localhost'):return True
    try:return ipaddress.ip_address(host.decode() if isinstance(host,bytes) else host).is_loopback
    except ValueError:return False
def install(root,deny_root=None):
    log=root/'runtime/offline_policy.jsonl';log.parent.mkdir(exist_ok=True)
    denied=Path(deny_root).resolve() if deny_root else None
    allowed=[root.resolve(),Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve()]
    def audit(event,args):
        if event in ['socket.connect','socket.getaddrinfo']:
            host=args[1][0] if event=='socket.connect' and isinstance(args[1],tuple) else args[0] if event=='socket.getaddrinfo' else None
            if not local(host):
                with log.open('a',encoding='utf-8') as stream:stream.write(json.dumps({'event':event,'blocked_non_loopback':True,'at':time.time()})+'\n')
                raise PermissionError('offline_egress_denied')
        if denied and event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(denied) and not any(path.is_relative_to(folder) for folder in allowed):raise PermissionError('verification_research_read_denied')
    sys.addaudithook(audit)
