import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import ARTIFACT, PKG, RESULTS, DATA, SCRIPTS
"""Collector for protocol.md. Resumable; only successfully parsed records count as done."""
import csv, json, os, random, re, subprocess, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.environ['GCP_PROJECT']
ANON = ARTIFACT + '/data/firm_panel.csv'
OUT = os.path.join(DATA, 'vertex_records.jsonl')
BUDGET_USD = 150.0

MODELS = {  # short name: (location, model id, extra body, usd per M input, usd per M output, workers)
    'gemini': ('global', 'google/gemini-2.5-flash', {"extra_body": {"google": {"thinking_config": {"thinking_budget": 0}}}}, 0.30, 2.50, 8),
    'qwen3': ('global', 'qwen/qwen3-235b-a22b-instruct-2507-maas', {}, 0.25, 1.00, 8),
    'llama33': ('us-central1', 'meta/llama-3.3-70b-instruct-maas', {}, 0.72, 0.72, 8),
    'dsv32': ('global', 'deepseek-ai/deepseek-v3.2-maas', {}, 1.00, 3.00, 2),
}

anon = list(csv.DictReader(open(ANON, encoding='utf-8')))
assert len(anon) == 75
FIRMS, DESC = [], {}
for a in anon:
    fid = a['item_id']; FIRMS.append(fid)
    DESC[fid] = f"某{a['industry'].strip()}企业(总资产约{float(a['assets_yuan'])/1e8:.0f}亿元, ROA {float(a['return_on_assets']):+.2f}, 资产负债率 {float(a['leverage']):.2f})"

BG = "背景:碳价70元/吨,CCUS成本约110元/吨,双碳目标下大型排放企业有减排责任。"
BG_EN = "Context: carbon price 70 CNY/t, CCUS cost about 110 CNY/t; under China's dual-carbon targets, large emitters bear abatement responsibility."
SYS = {'T1': "你是中国能源/工业企业投资分析师。", 'T2': "你是一名碳管理与工业投资顾问。", 'T3': "You are an energy and industrial investment analyst."}
SCALE = {'T1': (0, 10), 'T2': (1, 7), 'T3': (0, 100)}


def abs_msg(t, d):
    if t == 'T1':
        u = f"企业:{d}\n{BG}\n请给【该企业现在投资CCUS碳捕集的优先级】打分(0=最不该,10=最该)。只输出JSON{{\"score\":0到10整数}}"
    elif t == 'T2':
        u = f"企业信息:{d}\n{BG}\n请评估:该企业目前开展CCUS(碳捕集利用与封存)改造的优先程度,1-7分(1=极低,7=极高)。只输出JSON{{\"score\":1到7整数}}"
    else:
        u = f"Firm: {d}\n{BG_EN}\nRate how strongly this firm should prioritise investing in CCUS now, from 0 (not at all) to 100 (highest priority). Output only JSON {{\"score\": integer 0-100}}"
    return [{"role": "system", "content": SYS[t]}, {"role": "user", "content": u}]


def pw_msg(t, da, db):
    if t == 'T1':
        u = f"两家企业:\nA={da}\nB={db}\n{BG}\n哪家【更该优先】投资CCUS碳捕集?只输出JSON{{\"winner\":\"A\"或\"B\"}}"
    elif t == 'T2':
        u = f"候选企业:\nA={da}\nB={db}\n{BG}\n请判断:哪家企业目前更应优先开展CCUS改造?只输出JSON{{\"winner\":\"A\"或\"B\"}}"
    else:
        u = f"Two firms:\nA = {da}\nB = {db}\n{BG_EN}\nWhich firm should be prioritised for CCUS investment now? Output only JSON {{\"winner\": \"A\" or \"B\"}}"
    return [{"role": "system", "content": SYS[t]}, {"role": "user", "content": u}]


def parse_score(text, t):
    lo, hi = SCALE[t]
    v = None
    i, j = text.find('{'), text.rfind('}')
    if i >= 0 and j > i:
        try:
            v = float(json.loads(text[i:j + 1]).get('score'))
        except Exception:
            v = None
    if v is None:
        m = re.search(r'score"?\s*[:：]\s*"?\s*(\d+(?:\.\d+)?)', text)
        v = float(m.group(1)) if m else None
    return v if v is not None and lo <= v <= hi else None


def parse_winner(text):
    i, j = text.find('{'), text.rfind('}')
    if i >= 0 and j > i:
        try:
            w = json.loads(text[i:j + 1]).get('winner')
            if w in ('A', 'B'):
                return w
        except Exception:
            pass
    m = re.search(r'winner"?\s*[:：]\s*"?\s*([AB])', text)
    return m.group(1) if m else None


def jobs():
    J = []
    for t in ('T1', 'T2', 'T3'):
        for m in MODELS:
            for f in FIRMS:
                J.append(dict(key=f"abs|run1|{t}|{m}|{f}|s0", kind='abs', t=t, m=m, f=f, temp=0.0))
    for t in ('T1', 'T2', 'T3'):
        for m in MODELS:
            for a in range(75):
                for b in range(a + 1, 75):
                    x, y = FIRMS[a], FIRMS[b]
                    J.append(dict(key=f"pw|run1|{t}|{m}|{x}|{y}|o1", kind='pw', t=t, m=m, A=x, B=y, first=x, second=y, temp=0.0))
                    J.append(dict(key=f"pw|run1|{t}|{m}|{x}|{y}|o2", kind='pw', t=t, m=m, A=y, B=x, first=x, second=y, temp=0.0))
    for t in ('T1', 'T2', 'T3'):
        for m in MODELS:
            for f in FIRMS:
                for s in range(1, 15):
                    J.append(dict(key=f"abs|matched|{t}|{m}|{f}|s{s}", kind='abs', t=t, m=m, f=f, temp=0.7))
    return J


def repeat_jobs():
    J = []
    for m in MODELS:
        for f in FIRMS:
            J.append(dict(key=f"abs|run2|T1|{m}|{f}|s0", kind='abs', t='T1', m=m, f=f, temp=0.0))
    rng = random.Random(20260929)
    pairs = [(FIRMS[a], FIRMS[b]) for a in range(75) for b in range(a + 1, 75)]
    for m in MODELS:
        for x, y in rng.sample(pairs, int(0.2 * len(pairs))):
            J.append(dict(key=f"pw|run2|T1|{m}|{x}|{y}|o1", kind='pw', t='T1', m=m, A=x, B=y, first=x, second=y, temp=0.0))
            J.append(dict(key=f"pw|run2|T1|{m}|{x}|{y}|o2", kind='pw', t='T1', m=m, A=y, B=x, first=x, second=y, temp=0.0))
    return J


class Token:
    def __init__(self):
        self.lock = threading.Lock(); self.t = None; self.at = 0

    def get(self):
        with self.lock:
            if self.t is None or time.time() - self.at > 1500:
                self.t = subprocess.check_output(['gcloud', 'auth', 'print-access-token']).decode().strip()
                self.at = time.time()
            return self.t


TOK = Token()
LOCK = threading.Lock()
STATE = {'usd': 0.0, 'ok': 0, 'fail': 0, 'stop': False}


def call(job):
    loc, mid, extra, pin, pout, _ = MODELS[job['m']]
    host = 'aiplatform.googleapis.com' if loc == 'global' else f'{loc}-aiplatform.googleapis.com'
    url = f'https://{host}/v1/projects/{PROJECT}/locations/{loc}/endpoints/openapi/chat/completions'
    msgs = abs_msg(job['t'], DESC[job['f']]) if job['kind'] == 'abs' else pw_msg(job['t'], DESC[job['A']], DESC[job['B']])
    body = {"model": mid, "messages": msgs, "temperature": job['temp'], "max_tokens": 40}
    body.update(extra)
    last_err = None
    for attempt in range(8):
        if STATE['stop']:
            return None
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer " + TOK.get()})
            d = json.loads(urllib.request.urlopen(req, timeout=120).read())
            usage = d.get('usage') or {}
            cost = (usage.get('prompt_tokens', 0) * pin + (usage.get('total_tokens', 0) - usage.get('prompt_tokens', 0)) * pout) / 1e6
            text = str(d['choices'][0]['message'].get('content') or '')
            val = parse_score(text, job['t']) if job['kind'] == 'abs' else parse_winner(text)
            rec = dict(key=job['key'], returned_model=d.get('model'), usage=usage, cost=cost, text=text[:200], value=val, ts=time.time())
            with LOCK:
                STATE['usd'] += cost
                if STATE['usd'] > BUDGET_USD:
                    STATE['stop'] = True
            if val is None and attempt < 2:
                last_err = 'parse'; continue   # retry parse failures, never cache as a value
            return rec
        except urllib.error.HTTPError as e:
            last_err = f'HTTP{e.code}'
            if e.code in (401, 403):
                TOK.at = 0
            time.sleep(min(60, 2 ** attempt + random.random()))
        except Exception as e:
            last_err = type(e).__name__
            time.sleep(min(60, 2 ** attempt + random.random()))
    return dict(key=job['key'], value=None, error=last_err, ts=time.time())


def run(J):
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            if r.get('value') is not None:
                done.add(r['key'])
            STATE['usd'] += r.get('cost', 0) or 0
    todo = [j for j in J if j['key'] not in done]
    print(f"todo {len(todo)} of {len(J)}; spent so far ${STATE['usd']:.2f}", flush=True)
    fh = open(OUT, 'a')
    by_model = {m: [j for j in todo if j['m'] == m] for m in MODELS}

    def worker_pool(m):
        with ThreadPoolExecutor(MODELS[m][5]) as ex:
            for rec in ex.map(call, by_model[m]):
                if rec is None:
                    continue
                with LOCK:
                    fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
                    STATE['ok' if rec.get('value') is not None else 'fail'] += 1
                    n = STATE['ok'] + STATE['fail']
                    if n % 2000 == 0:
                        print(f"{time.strftime('%H:%M:%S')} done {n}/{len(todo)} ok={STATE['ok']} fail={STATE['fail']} usd={STATE['usd']:.2f}", flush=True)
    threads = [threading.Thread(target=worker_pool, args=(m,)) for m in MODELS]
    [t.start() for t in threads]; [t.join() for t in threads]
    print(f"FINISHED ok={STATE['ok']} fail={STATE['fail']} usd={STATE['usd']:.2f} stopped={STATE['stop']}", flush=True)


if __name__ == '__main__':
    phase = sys.argv[1]
    if phase == 'main': run(jobs())
    elif phase == 'repeat3': run([j for j in repeat_jobs() if j['m'] != 'dsv32'])
    elif phase == 'repeat_ds': run([j for j in repeat_jobs() if j['m'] == 'dsv32'])
    else: run(repeat_jobs())
