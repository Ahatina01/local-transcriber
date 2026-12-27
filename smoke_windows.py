"""Exercise the packaged EXE from a clean application-data directory."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import wave

BASE = 'http://127.0.0.1:8767'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def request(path, data=None, token=None):
    headers = {'X-Token':token} if token else {}
    with OPENER.open(urllib.request.Request(BASE+path,data=data,headers=headers),timeout=30) as response:
        return response.read()

def test(exe, model, fixtures, output, enable_summary):
    with tempfile.TemporaryDirectory(prefix='profile-',dir=exe.parent) as tmp:
        folder = Path(tmp)
        local = folder/'profile'
        local.mkdir()
        wav = folder/'silence.wav'
        with wave.open(str(wav),'wb') as audio:
            audio.setparams((1,2,16000,0,'NONE',''))
            audio.writeframes(b'\x00'*(3*16000*2))
        cases = [('silence.wav', wav.read_bytes(), 'silence'), ('broken.ogg', b'not audio', 'corrupt')]
        if fixtures:
            for ext in ('wav','mp3','ogg','mp4'):
                name = 'test-ru.'+ext
                cases.append((name,(fixtures/name).read_bytes(),'speech'))
            with wave.open(str(fixtures/'test-ru.wav'),'rb') as clip:
                params = clip.getparams()
                sample = clip.readframes(clip.getnframes())
            long = folder/'long-12min.wav'
            with wave.open(str(long),'wb') as audio:
                audio.setparams(params)
                clip_frames = len(sample)//(params.nchannels*params.sampwidth)
                silence = b'\x00' * (params.framerate*params.nchannels*params.sampwidth)
                for _ in range(7):
                    audio.writeframesraw(sample)
                    missing = 100*params.framerate-clip_frames
                    for _ in range(missing//params.framerate):
                        audio.writeframesraw(silence)
                    audio.writeframesraw(silence[:missing%params.framerate*params.nchannels*params.sampwidth])
                audio.writeframesraw(sample)
            cases.append((long.name,long.read_bytes(),'long'))

        env = dict(os.environ,LOCALAPPDATA=str(local),
                   TRANSCRIBER_DISABLE_SUMMARY='0' if enable_summary else '1',TRANSCRIBER_NO_BROWSER='1',
                   HTTP_PROXY='http://127.0.0.1:9',HTTPS_PROXY='http://127.0.0.1:9',
                   ALL_PROXY='http://127.0.0.1:9',NO_PROXY='127.0.0.1,localhost',
                   PATH=str(Path(os.environ['SystemRoot'])/'System32'))
        if model is not None:
            env['TRANSCRIBER_WHISPER'] = str(model)
        else:
            env.pop('TRANSCRIBER_WHISPER',None)
        env.pop('PYTHONPATH',None)
        env.pop('PYTHONHOME',None)
        try:
            request('/')
        except OSError:
            pass
        else:
            raise RuntimeError('Close any previous stable instance before running the smoke test.')
        child = subprocess.Popen([str(exe)],cwd=folder,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        records = []
        try:
            deadline = time.monotonic()+120
            while time.monotonic()<deadline:
                if child.poll() is not None:
                    raise RuntimeError(f'EXE exited during startup: {child.returncode}')
                try:
                    page = request('/').decode('utf-8')
                    token = re.search("const token='([^']+)'",page)[1]
                    break
                except OSError:
                    time.sleep(.5)
            else:
                raise TimeoutError('EXE startup')
            assert 'local-transcriber-stable' in page
            try:
                request('/status')
            except urllib.error.HTTPError as error:
                assert error.code == 403
            else:
                raise AssertionError('Anonymous result access')
            if enable_summary:
                for _ in range(25):
                    models=json.loads(request('/models',token=token))['models']
                    if any(m['name']=='qwen3:4b-instruct' for m in models):
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError('Local Qwen not available')
                cases.append(('summary.txt','Анна подготовит отчёт до пятницы.'.encode(),'summary'))
            for name,data,mode in cases:
                query={'name':name}
                if mode=='summary':
                    query['model']='qwen3:4b-instruct'
                start=time.monotonic()
                request('/upload?'+urllib.parse.urlencode(query),data,token)
                progress=set()
                for _ in range(1800):
                    if child.poll() is not None:
                        raise RuntimeError(f'EXE exited while processing {name}: {child.returncode}')
                    state=json.loads(request('/status',token=token))
                    if state.get('progress') is not None:
                        progress.add(round(state['progress'],2))
                    if not state['busy']:
                        break
                    time.sleep(.5)
                else:
                    raise TimeoutError(name)
                record={'name':name,'mode':mode,'seconds':round(time.monotonic()-start,2),
                        'progress_samples':len(progress),'stage':state['stage'],'text':state['text'],'summary':state['summary']}
                if mode=='corrupt':
                    assert 'повреждён' in state['error'], state
                else:
                    assert not state['error'], state
                    assert request('/download/txt',token=token).decode().replace('\r\n','\n') == state['text']
                    assert state['text'] in request('/download/md',token=token).decode().replace('\r\n','\n')
                    if mode=='silence':
                        assert state['text']==''
                    if mode in ('speech','long'):
                        assert 'Анна подготовит коммерческое предложение' in state['text'],state
                        assert '120 тысяч рублей' in state['text'],state
                        subtitles=request('/download/srt',token=token).decode()
                        assert '-->' in subtitles
                        if mode=='long':
                            assert '00:11:4' in subtitles and len(progress)>=3, record
                            assert state['text'].count('120 тысяч рублей')==8, record
                    if mode=='summary':
                        assert 'до пятницы' in state['summary'],state
                records.append(record)
                print(f"PASS {name} ({record['seconds']} s)",flush=True)
                if output:
                    output.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
            request('/shutdown',b'',token)
            assert child.wait(timeout=45)==0
        finally:
            if output:
                for name in ('launcher.log','ollama.log','speech.log'):
                    log=local/'LocalTranscriber'/'logs'/name
                    if log.is_file():
                        output.with_name(output.stem+'-'+name).write_bytes(log.read_bytes())
            if child.poll() is None:
                if 'token' in locals():
                    try:
                        request('/shutdown',b'',token)
                        child.wait(timeout=25)
                    except (OSError,subprocess.TimeoutExpired):
                        child.terminate()
                else:
                    child.terminate()
                child.wait(timeout=10)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('exe',type=Path)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--download-model',action='store_true')
    parser.add_argument('--bundled-model',action='store_true',help='Use the portable model beside the EXE.')
    parser.add_argument('--fixtures',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--summary',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='local-transcriber-model-') as tmp:
        model = args.model.resolve() if args.model else Path(tmp)
        if args.download_model:
            from setup_local import prepare
            prepare(model,lambda _message:None)
        elif args.bundled_model:
            model = None
        elif not args.model:
            parser.error('Specify --model or --download-model.')
        test(args.exe.resolve(),model,args.fixtures,args.output,args.summary)

if __name__=='__main__':
    main()
