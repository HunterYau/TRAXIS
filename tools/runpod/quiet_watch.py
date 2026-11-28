"""Run an existing download watcher without Windows SSH/SCP console popups.

Only process-creation flags change. Existing watcher files and all remote
simulation behavior remain untouched. Also supports older TRAXIS watchers.
"""
import argparse,os,runpy,subprocess,sys,types
from pathlib import Path


class QuietSubprocess:
    def __getattr__(self,name):
        value=getattr(subprocess,name)
        if name not in ('check_output','run','Popen'):return value
        def hidden(*args,**kwargs):
            kwargs['creationflags']=kwargs.get('creationflags',0)|getattr(subprocess,'CREATE_NO_WINDOW',0x08000000)
            return value(*args,**kwargs)
        return hidden


def quiet_function(function,windows=None):
    if not (os.name=='nt' if windows is None else windows):return function
    namespace=dict(function.__globals__,subprocess=QuietSubprocess())
    result=types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=function.__kwdefaults__
    return result


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--script',type=Path,required=True)
    parser.add_argument('arguments',nargs=argparse.REMAINDER);args=parser.parse_args()
    argv=args.arguments
    if argv[:1]==['--']:argv=argv[1:]
    if argv[:1]!=['watch']:raise ValueError('This wrapper only permits the local watch action')
    script=args.script.resolve(strict=True)
    module=runpy.run_path(str(script),run_name='traxis_quiet_download_watcher')
    watch=quiet_function(module['watch']);entry=module['main']
    entry.__globals__['watch']=watch
    sys.argv=[str(script),*[v for v in argv if v!='--detach']]
    entry()


if __name__=='__main__':main()
