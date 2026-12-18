import os, json, subprocess, tempfile, shutil, shlex
from pathlib import Path
root=Path(__file__).resolve().parents[2]
os.environ.pop("NEFON_CONFIG", None)
count=0
def check(changes=None, expected=(), opts=(), invalid=False, mia=False, legacy=False):
    global count
    c=json.loads((root/'config.json').read_text())
    for path,value in (changes or {}).items():
        group,key=path.split('.')
        c[group][key]=value
    if legacy: del c['mia']
    launcher = 'nefon-0428-mia' if mia else 'nefon-0428'
    (d/'config.json').write_text(json.dumps(c))
    p=subprocess.run([d/launcher,'--print-profile',*opts],capture_output=True,text=True)
    assert (p.returncode==64 if invalid else p.returncode==0), (changes,p.stderr)
    assert all(t in p.stdout for t in expected),(changes,expected,p.stdout)
    count+=1
    return p.stdout
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    for name in ('nefon-0428','nefon-0428-mia','launch_config.py'): shutil.copy(root/name,d)
    def signature(profile):
        return ([x for x in profile.splitlines() if x.startswith(('NEFON_', 'HF_'))],shlex.split(profile.splitlines()[-1])[1:])
    a=check()
    env,args=signature(a)
    assert 'NEFON_GAAD_LITE=1' in env and 'NEFON_GAAD_MAX_K=5' in env
    assert 'opt_mask=1111' in a and 'trim_mask=111' in a
    for k in ('--max-context','--vram-kv-cap','--mtp-kv-cap'):
        assert args[args.index(k)+1]=='262144'

    assert signature(check(legacy=True)) == signature(a)
    check(mia=True, legacy=True, invalid=True)
    profile = check(mia=True, expected=['build-mia/nefon-serve', 'codebook=MCG',
        'opt_mask=1111', 'trim_mask=111', 'gaad=on', '--port 8080',
        '--model-id qwen4-35b-a3b-exl3-24gb', '--kv-cache kvarn-k4v2',
        '--mtp-kv-cache kvarn-k4v2', '--mtp-kv-cap 262144',
        '--max-context 262144', '--vram-kv-cap 262144'])
    assert 'MACaQ-R' not in profile
    def same_settings(mac, mia):
        mac_env, mac_args = signature(mac)
        mia_env, mia_args = signature(mia)
        for flag in ('--model', '--model-id'):
            i = mac_args.index(flag) + 1
            assert mac_args[i] != mia_args[i]
            mia_args[i] = mac_args[i]
        assert mac_env == mia_env and mac_args == mia_args
    same_settings(a, profile)
    custom = {'mia.path':'/models/Mia with spaces', 'mia.id':'mia-test'}
    out = check(custom, ['--model-id mia-test'], mia=True)
    assert signature(out)[1][1] == custom['mia.path']
    assert signature(check(custom)) == signature(a)
    old = {'mia.capacity_tokens':131072, 'mia.main_type':'kvarn-k4v4', 'mia.mtp_type':'kvarn-k4v4'}
    assert signature(check(old, mia=True)) == signature(profile)
    for changes in ({'kv_cache.capacity_tokens':65536}, {'kv_cache.max_context':32768},
                    {'kv_cache.main_type':'int8','kv_cache.mtp_type':'int8'},
                    {'mtp.enabled':0,'prefix_cache.tail_cache':1}, {'gaad.max_k':3}):
        same_settings(check(changes), check(changes, mia=True))
    check(mia=True,opts=['--port','8080'],expected=['--port 8080'])
    check({'server.port':8123},mia=True,expected=['--port 8123'])
    check({'server.port':8123},mia=True,opts=['--port','8080'],expected=['--port 8080'])
    check(mia=True,opts=['--port','65536'],invalid=True)
    for opts in (['--preset','performance'],['--preset','safe'],['--gaad','on'],['--gaad','off'],
                 ['--opt-mask','0110'],['--vram-trim-mask','110'],['--vram-canaries'],
                 ['--mtp-format','kvarn-k4v4']):
        same_settings(check(opts=opts), check(mia=True,opts=opts))
    for changes in ({'mia.path':'relative'},{'mia.typo':1},{'mia.id':''}):
        check(changes,mia=True,invalid=True)
    check(expected=['gaad=off','opt_mask=0000'],opts=['--preset','safe'])
    check(expected=['gaad=off','opt_mask=1111'],opts=['--gaad','off'])
    check(expected=['mtp=auto','--port 8080'],opts=['--preset','experimental'])
    check({'gaad.max_k':3},['NEFON_GAAD_MAX_K=3'])
    check({'server.port':8123},['--port 8123'])
    check({'server.port':8123},['--port 8123'],opts=['--preset','auto'])
    check(expected=['--port 8080'],opts=['--preset','auto','--port','8080'])
    check({'server.max_batch':2},invalid=True)
    check({'kv_cache.capacity_tokens':131072},['--mtp-kv-cap 131072','--vram-kv-cap 131072','--max-context 131072','trim_mask=111','gaad=on','--port 8080'])
    for body in ('kvarn-k4v2','kvarn-k4v4','int8'):
        for mtp in ('kvarn-k4v2','kvarn-k4v4','int8','auto'):
            config={'kv_cache.main_type':body,'kv_cache.mtp_type':mtp}
            trim='101' if 'int8' in (body,mtp) else '111'
            expect=['--kv-cache '+body,'--mtp-kv-cache '+mtp,'trim_mask='+trim,
                    'NEFON_W5_SHARE_MTP_ROTOR='+trim[1],'NEFON_GAAD_LITE=1',
                    'opt_mask=1111','--port 8080','--mtp-kv-cap 262144']
            same_settings(check(config,expect),check(config,expect,mia=True))
            check(config,['gaad=off','opt_mask=0000'],opts=['--preset','safe'])
            check(config,['gaad=off'],opts=['--vram-canaries'])
            if trim=='101':
                check(config,opts=['--vram-trim-mask','111'],invalid=True)
    both_int8={'kv_cache.main_type':'int8','kv_cache.mtp_type':'int8'}
    check({**both_int8,'kv_cache.max_context':131072,'qsa.q_f16_direct':0},
          ['--max-context 131072','trim_mask=101','gaad=on'])
    check({**both_int8,'vram.arena_mib':23000},['trim_mask=000','gaad=off'])
    check({'kv_cache.capacity_tokens':262145,'kv_cache.max_context':262145},
          ['trim_mask=000','gaad=off'])
    check(opts=['--mtp-format','int8'],expected=['trim_mask=101','gaad=on'])
    check(opts=['--preset','k4v4'],expected=['--mtp-kv-cache kvarn-k4v4','gaad=on'])
    check({'prefix_cache.ram_gib':4,'prefix_cache.kv_percent':75},['--prefix-ring-gib 4 --prefix-kv-pct 75'])
    check({'prefix_cache.enabled':0},['--no-prefix-ring','trim_mask=000'])
    out=check({'mtp.enabled':0,'server.max_batch':2},['--max-batch 2','mtp=off','trim_mask=000'])
    assert '--mtp' not in out
    check({'qsa.q_f16_direct':0},['trim_mask=110'])
    check({'mtp.accepted_refresh':0},['opt_mask=1011','gaad=off'])
    check({'server.default_max_tokens':8192,'server.think_budget':512},['--default-max-tokens 8192','--think-budget 512'])
    name='/models/a b;$test'
    assert signature(check({'model.path':name}))[1][1]==name
    for path,value in [('mtp.enabled',True),('hc.fp16',2),('gaad.max_k',6),('model.path','relative'),('server.port',65536),('qsa.typo',1),('server.host','0.0.0.0'),('server.default_max_tokens',40000),('kv_cache.main_type','auto'),('vram.arena_mib',1000),('model.id','x\ny')]:
        check({path:value},invalid=True)
    for opts in (['--port','0'],['--gaad','x'],['--preset','safe','--gaad','on']):
        check(opts=opts,invalid=True)
    for group,fields in json.loads((root/'config.json').read_text()).items():
        if not isinstance(fields,dict): continue
        for key,val in fields.items():
            if val not in (0,1) or key in ('device','max_batch','arena_mib','tail_cache'): continue
            out=check({group+'.'+key:1-val})
            same_settings(out, check({group+'.'+key:1-val}, mia=True))
            assert signature(out)!=signature(a),(group,key)
print(count,'checks passed')
