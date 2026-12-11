"""Initialize the live transport on LOOPBACK only; reads only, no robot commands."""
import multiprocessing as mp
from g1_control.transport import sdk_process


def main():
    parent, child = mp.get_context('spawn').Pipe()
    process = mp.get_context('spawn').Process(target=sdk_process,args=(child,'127.0.0.1'))
    process.start(); child.close()
    try:
        assert parent.poll(10), 'SDK did not initialize'
        result=parent.recv(); assert result['ok'],result
        parent.send({'method':'GetFsmId','args':[]})
        assert parent.poll(3), 'Read-only query did not finish'
        response=parent.recv()
        assert response['ok'],response
        assert response['result'][0]==3102, response
        print('DDS process initialized on loopback. Read-only FSM query returned expected 3102 (no matched service reader).')
    finally:
        try: parent.send({'method':'close'})
        except (EOFError,BrokenPipeError): pass
        process.join(3)
        if process.is_alive(): process.terminate(); process.join(1)
        parent.close()


if __name__=='__main__': main()
