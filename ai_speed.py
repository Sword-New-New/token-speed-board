#!/usr/bin/env python3
"""本地 AI 输出速度监控台：Claude Code + Codex + Antigravity + DeepSeek Harness。

只读取本机会话记录，不联网、不修改记录；只用 Python 标准库。
启动后在屏幕角落显示一个置顶悬浮窗；双击它打开浏览器里的详细面板 (127.0.0.1)。

口径：每一次模型请求单独计算
  速度 = 输出 tokens ÷ (生成结束 − 请求发出)
  输出包含思考/推理、正文和工具调用参数；耗时包含首 token 等待，不含工具执行。
首 token：
  Codex  记录里有精确值，但每轮对话只有一个，记在该轮第一次请求上。
  Claude 记录里没有首 token，只能算"首块"：请求发出 → 第一块内容写完，是首 token 的上限。
  Antigravity 同理，记录的是思考结束、第一块可见内容出来的时间，也是上限。
  DeepSeek Harness 记录了每个流式分片的到达时间，第一片就是首 token，是精确值。

用法:
  python3 ai_speed.py              # 悬浮窗（左键拖动，双击打开详细面板，右键菜单）
  python3 ai_speed.py --web        # 不要悬浮窗，直接打开浏览器面板
  python3 ai_speed.py --port 9000
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import re
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# 可选：指定挂载的 Windows Users 目录，自动识别里面有会话记录的用户。
WIN_USERS = os.environ.get('AI_SPEED_WINDOWS_USERS', '')
def homes():
    out = [(os.path.expanduser('~'), '')]
    if WIN_USERS:
        out += [(h.rstrip('/'), 'Win') for h in sorted(glob.glob(f'{WIN_USERS}/*/'))
                if os.path.isdir(h + '.claude') or os.path.isdir(h + '.codex')
                or os.path.isdir(h + '.gemini/antigravity') or os.path.isdir(h + '.dsh')]
    return out
CACHE_FILE = os.path.expanduser('~/.cache/ai-speed/state-v4.pkl')
RANGES = {'1h': 3600, '24h': 86400, '7d': 7 * 86400, '30d': 30 * 86400, 'all': None}
TS_RE = re.compile(r'"timestamp":"([^"]+)"')
CWD_RE = re.compile(r'"cwd":"((?:[^"\\]|\\.)*)"')
TTFT_RE = re.compile(r'"time_to_first_token_ms":(\d+)')


def parse_ts(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


def project_name(cwd):
    return re.split(r'[\\/]', cwd.rstrip('/\\'))[-1] or cwd


# ---------- Antigravity：记录是 SQLite 里的 protobuf，这里只按字段号解码需要的部分 ----------

def pb_fields(b):
    """把一段 protobuf 拆成 {字段号: [值, ...]}；变长字段保留原始 bytes。"""
    out, i, n = {}, 0, len(b)
    while i < n:
        key = shift = 0
        while True:
            x = b[i]; i += 1
            key |= (x & 0x7f) << shift; shift += 7
            if x < 0x80:
                break
        wt = key & 7
        if wt == 0 or wt == 2:
            v = shift = 0
            while True:
                x = b[i]; i += 1
                v |= (x & 0x7f) << shift; shift += 7
                if x < 0x80:
                    break
            if wt == 2:
                v, i = b[i:i + v], i + v
        elif wt == 1:
            v, i = b[i:i + 8], i + 8
        elif wt == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise ValueError('bad wire type')
        out.setdefault(key >> 3, []).append(v)
    return out


def pb_time(b):
    f = pb_fields(b)
    return f.get(1, [0])[0] + f.get(2, [0])[0] / 1e9


# ---------- 解析器：逐行喂入，可以从上次的位置继续 ----------

class ClaudeParser:
    """api-request 记录 = 请求发出；同一 message.id 的最后一条 assistant 记录 = 生成结束。

    第一条 assistant 记录 = 第一块内容写完，用作首 token 的上限（ttft）。
    少数请求前面没有 api-request 记录，算不了速度（start 为 None），但用量照样统计。
    """

    def __init__(self):
        self.rows, self.open, self.pending, self.cwd = [], {}, None, ''

    def feed(self, line):
        if '"type":"assistant"' not in line and '"type":"api-request"' not in line:
            return
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            return
        t, stamp = d.get('type'), d.get('timestamp')
        if not stamp:
            return
        if d.get('cwd'):
            self.cwd = d['cwd']
        if t == 'api-request':
            self.pending = parse_ts(stamp)
        elif t == 'assistant':
            m = d.get('message') or {}
            mid = m.get('id')
            if not mid or m.get('model') == '<synthetic>':
                return
            now = parse_ts(stamp)
            u = m.get('usage') or {}
            out = u.get('output_tokens') or 0
            r = self.open.get(mid)
            if r is None:
                r = {'agent': 'claude', 'model': m.get('model') or '?',
                     'project': project_name(self.cwd), 'start': self.pending,
                     'end': now, 'out': out,
                     'ttft': now - self.pending if self.pending is not None else None}
                self.rows.append(r)
                self.open = {mid: r}  # 只有最新一条消息还可能继续写入
                self.pending = None
            else:
                r['end'] = max(r['end'], now)
                r['out'] = max(r['out'], out)
            # Claude 的 input_tokens 不含缓存，三项相加才是完整输入
            r['cread'] = u.get('cache_read_input_tokens') or 0
            r['cwrite'] = u.get('cache_creation_input_tokens') or 0
            r['inp'] = (u.get('input_tokens') or 0) + r['cread'] + r['cwrite']
            r['reasoning'] = (u.get('output_tokens_details') or {}).get('thinking_tokens') or 0


class CodexParser:
    """请求发出 = 最近一次用户消息 / 工具结果；生成结束 = token_usage_record。

    旧版 Codex 只有 token_count，它写在工具结果之后，时间不可信，所以不统计。

    Codex 的工具输出行可能非常大，只看行首判断类型，必要时才做 JSON 解析。
    """

    def __init__(self):
        self.rows, self.model, self.cwd = [], '?', ''
        self.start = None
        self.turn_open = False  # 本轮还没有出现第一次请求
        self.turn_row = None    # 本轮第一次请求，task_complete 时把首 token 记上去

    def feed(self, line):
        head = line[:240]
        m = TS_RE.match(line, 1) if line.startswith('{"timestamp"') else TS_RE.search(head)
        if not m:
            return
        if '"type":"response_item","payload":{"type":"' in head:
            if '_call_output"' in head[:200]:
                self.start = parse_ts(m.group(1))
            return
        if '"type":"item_completed"' in head:
            if '"item":{"type":"UserMessage"' in line[:600]:
                self.start = parse_ts(m.group(1))
            return
        if '"type":"task_started"' in head or '"type":"compacted"' in head:
            self.start = parse_ts(m.group(1))
            if '"type":"task_started"' in head:
                self.turn_open, self.turn_row = True, None
            return
        if '"type":"task_complete"' in head:
            t = TTFT_RE.search(line)
            if t and self.turn_row is not None:
                self.turn_row['ttft'] = int(t.group(1)) / 1000
            self.turn_row = None
            return
        if '"type":"session_meta"' in head:
            c = CWD_RE.search(line[:4000])
            if c:
                self.cwd = json.loads('"' + c.group(1) + '"')
            return
        if '"type":"token_usage_record"' not in head and '"type":"turn_context"' not in head:
            return
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            return
        p = d.get('payload') or {}
        now = parse_ts(m.group(1))
        if d.get('type') == 'turn_context':
            self.model = p.get('model') or self.model
            self.cwd = p.get('cwd') or self.cwd
            return
        usage = p.get('usage')
        if isinstance(usage, dict):
            # Codex 的 input_tokens 已包含缓存命中部分
            start = self.start if self.start is not None and now > self.start else None
            self.rows.append({'agent': 'codex', 'model': self.model,
                              'project': project_name(self.cwd), 'start': start,
                              'end': now, 'out': usage.get('output_tokens') or 0,
                              'reasoning': usage.get('reasoning_output_tokens') or 0,
                              'inp': usage.get('input_tokens') or 0,
                              'cread': usage.get('cached_input_tokens') or 0,
                              'cwrite': usage.get('cache_write_input_tokens') or 0})
            if self.turn_open:
                self.turn_row, self.turn_open = self.rows[-1], False
            self.start = now


class AntigravityParser:
    """一个会话一个 .db。steps 表里 step_type=15 是一次模型回复，它的 metadata：
    1 = 请求发出，6 = 第一块可见内容（思考之后），7 = 生成结束，9 = 用量。
    用量：2 未缓存输入，5 缓存命中，3 输出（= 9 思考 + 10 正文）。
    模型名在 gen_metadata 里，用回复 id 对上。
    数据库还在被写，每次有变化就整库重读（单个会话很小）。
    """
    feed = None  # 不是逐行格式

    def __init__(self):
        self.rows = []

    def read(self, path, projects):
        uri = 'file:' + urllib.request.pathname2url(path) + '?mode=ro'
        con = sqlite3.connect(uri, uri=True, timeout=1)
        try:
            models = {}
            for (b,) in con.execute('select data from gen_metadata'):
                try:
                    m = pb_fields(pb_fields(b)[1][0])
                    rid = pb_fields(m[4][0]).get(11, [b''])[0].decode()
                    models[rid] = m[19][0].decode()
                except (KeyError, IndexError, ValueError, UnicodeDecodeError):
                    continue
            last_model = next(reversed(models.values()), '?') if models else '?'
            project = projects.get(os.path.basename(path)[:-3], '')
            rows = []
            for (b,) in con.execute('select metadata from steps where step_type = 15 order by idx'):
                try:
                    m = pb_fields(b)
                    if 7 not in m or 9 not in m:
                        continue  # 还在生成
                    u = pb_fields(m[9][0])
                    start, end = pb_time(m[1][0]), pb_time(m[7][0])
                    first = pb_time(m[6][0]) if 6 in m else None
                    rid = u.get(11, [b''])[0].decode()
                except (KeyError, IndexError, ValueError, UnicodeDecodeError):
                    continue
                cread = u.get(5, [0])[0]
                rows.append({'agent': 'antigravity', 'model': models.get(rid, last_model),
                             'project': project, 'start': start, 'end': end,
                             'out': u.get(3, [0])[0], 'reasoning': u.get(9, [0])[0],
                             'ttft': first - start if first and first >= start else None,
                             'inp': u.get(2, [0])[0] + cread, 'cread': cread, 'cwrite': 0})
            self.rows = rows
        finally:
            con.close()


class DshParser:
    """DeepSeek Harness：一个会话一个 session.v4.jsonl.zstd，整个文件压缩，有变化就整份重读。

    step/start = 请求发出；assistant/message = 生成结束，带用量和每个流式分片的到达时间。
    用量：inputTokens 不含缓存，加上 cacheRead/cacheWrite 才是完整输入；没有单独的思考 token 数。
    续接、分叉出来的会话会把旧历史整段抄进新文件，所以行里带上消息 id，汇总时按 id 去重。
    """

    def __init__(self):
        self.rows, self.start, self.cwd = [], None, ''

    def feed(self, line):
        if '"type":"session"' not in line[:20] and '"type":"step/start"' not in line[:30] \
                and '"type":"assistant/message"' not in line[:40]:
            return
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            return
        t = d.get('type')
        if t == 'session':
            self.cwd = d.get('cwd') or ''
            return
        if t == 'step/start':
            self.start = d['time'] / 1000
            return
        x = d.get('data') or {}
        m = x.get('message') or {}
        u = x.get('usage')
        if not isinstance(u, dict) or not m.get('id'):
            return
        src = m.get('source') or {}
        resp = (src.get('replayState') or {}).get('response') or {}
        end = d['time'] / 1000
        start = self.start if self.start is not None and end > self.start else None
        s = x.get('stream') or []
        first = (s[0].get('time') or s[0].get('time0')) / 1000 if s and (s[0].get('time') or s[0].get('time0')) else None
        cread, cwrite = u.get('cacheReadTokens') or 0, u.get('cacheWriteTokens') or 0
        self.rows.append({'agent': 'dsh', 'id': m['id'],
                          'model': resp.get('responseModel') or src.get('model') or '?',
                          'project': project_name(self.cwd), 'start': start, 'end': end,
                          'out': u.get('outputTokens') or 0, 'reasoning': 0,
                          'ttft': first - start if start is not None and first and first >= start else None,
                          'inp': (u.get('inputTokens') or 0) + cread + cwrite,
                          'cread': cread, 'cwrite': cwrite})
        self.start = None


def antigravity_projects(root):
    """会话 id -> 工作区目录名，从 Antigravity 自己的会话摘要库里查。"""
    out = {}
    try:
        uri = 'file:' + urllib.request.pathname2url(root + '/conversation_summaries.db') + '?mode=ro'
        con = sqlite3.connect(uri, uri=True, timeout=1)
        try:
            for cid, ws in con.execute('select conversation_id, workspace_uris from conversation_summaries'):
                try:
                    first = (json.loads(ws) or [''])[0]
                except ValueError:
                    continue
                out[cid] = project_name(urllib.request.url2pathname(urlparse(first).path))
        finally:
            con.close()
    except sqlite3.Error:
        pass
    return out


# ---------- 文件扫描与缓存 ----------

class Store:
    def __init__(self):
        self.lock = threading.Lock()
        self.files = {}  # path -> {'sig', 'offset', 'parser'}
        self.version = ''
        self.dirty = False
        self.last_save = 0
        self.min_tokens = 100  # 悬浮窗用的门槛，跟着页面"忽略短请求"的选择走
        self.load()

    def load(self):
        try:
            with open(CACHE_FILE, 'rb') as f:
                files = pickle.load(f)
            if isinstance(files, dict):
                self.files = files
        except (OSError, pickle.PickleError, EOFError, AttributeError, ImportError):
            pass

    def save(self, force=False):
        if not self.dirty or (not force and time.time() - self.last_save < 30):
            return
        try:
            os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
            tmp = CACHE_FILE + '.tmp'
            with open(tmp, 'wb') as f:
                pickle.dump(self.files, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, CACHE_FILE)
            self.dirty, self.last_save = False, time.time()
        except OSError:
            pass

    @staticmethod
    def list_files():
        out = []
        for home, _ in homes():
            out += [(p, ClaudeParser) for p in glob.glob(f'{home}/.claude/projects/**/*.jsonl', recursive=True)]
            for d in ('sessions', 'archived_sessions'):  # Codex 归档的旧会话也算
                plain = set(glob.glob(f'{home}/.codex/{d}/**/*.jsonl', recursive=True))
                out += [(p, CodexParser) for p in plain]
                out += [(p, CodexParser) for p in glob.glob(f'{home}/.codex/{d}/**/*.jsonl.zst', recursive=True)
                        if p[:-4] not in plain]
            out += [(p, AntigravityParser)
                    for p in glob.glob(f'{home}/.gemini/antigravity/conversations/*.db')]
            out += [(p, DshParser)
                    for p in glob.glob(f'{home}/.dsh/sessions/**/session.v4.jsonl.zstd', recursive=True)]
        return out

    def update_file(self, path, cls):
        try:
            st = os.stat(path)
        except OSError:
            return
        sig = (st.st_mtime_ns, st.st_size)
        if cls is AntigravityParser:  # 新内容先写进 -wal，主库可能好久不变
            try:
                wal = os.stat(path + '-wal')
                sig += (wal.st_mtime_ns, wal.st_size)
            except OSError:
                pass
        entry = self.files.get(path)
        if entry and entry['sig'] == sig and isinstance(entry['parser'], cls):
            return
        if cls is AntigravityParser:
            parser = AntigravityParser()
            try:
                parser.read(path, antigravity_projects(os.path.dirname(os.path.dirname(path))))
            except sqlite3.Error:
                return  # 正被写入或锁住，下一轮再读
            self.files[path] = {'sig': sig, 'offset': len(parser.rows), 'parser': parser}
            self.dirty = True
            return
        if path.endswith(('.zst', '.zstd')):
            try:
                data = subprocess.run(['zstd', '-dcq', '--', path], capture_output=True, check=True).stdout
            except (OSError, subprocess.CalledProcessError):
                return
            parser = cls()
            for line in data.decode('utf-8', 'replace').splitlines():
                parser.feed(line)
            self.files[path] = {'sig': sig, 'offset': len(data), 'parser': parser}
            self.dirty = True
            return
        # 普通文件只读新追加的部分；文件变短说明被替换，从头再读
        if not entry or not isinstance(entry['parser'], cls) or st.st_size < entry['offset']:
            entry = {'sig': None, 'offset': 0, 'parser': cls()}
        try:
            with open(path, 'rb') as f:
                f.seek(entry['offset'])
                chunk = f.read()
        except OSError:
            return
        end = chunk.rfind(b'\n') + 1  # 最后一行可能还没写完
        for line in chunk[:end].decode('utf-8', 'replace').splitlines():
            entry['parser'].feed(line)
        entry['offset'] += end
        entry['sig'] = sig if end == len(chunk) else None
        self.files[path] = entry
        self.dirty = True

    def scan(self):
        with self.lock:
            found = self.list_files()
            for path, cls in found:
                self.update_file(path, cls)
            alive = {p for p, _ in found}
            for p in list(self.files):
                if p not in alive and not os.path.exists(p):
                    del self.files[p]  # 记录被清理时就不再显示
            sigs = sorted((p, e['offset']) for p, e in self.files.items())
            self.version = hashlib.md5(repr(sigs).encode()).hexdigest()[:12]
            self.save()

    def all_rows(self):
        """(路径, 行)；带 id 的行（DeepSeek Harness）同一条消息只算一次。调用方需持有锁。"""
        seen = set()
        for path, e in self.files.items():
            for r in e['parser'].rows:
                rid = r.get('id')
                if rid is not None:
                    if rid in seen:
                        continue
                    seen.add(rid)
                yield path, r

    def latest(self, agent, n=30, min_tokens=None):
        if min_tokens is None:
            min_tokens = self.min_tokens
        with self.lock:
            rows = [r for _, r in self.all_rows()
                    if r['agent'] == agent and r['out'] >= min_tokens
                    and r['start'] is not None and r['end'] > r['start']]
        rows.sort(key=lambda r: r['end'])
        return rows[-n:]

    def latest_ttft(self, agent, n=10):
        """首 token 不受最少 token 数过滤：短请求的等待时间同样有意义。"""
        with self.lock:
            rows = [r for _, r in self.all_rows()
                    if r['agent'] == agent and r.get('ttft') is not None]
        rows.sort(key=lambda r: r['end'])
        return [r['ttft'] for r in rows[-n:]]

    def query(self, rng):
        """返回时间范围内的全部请求；"忽略短请求"只影响速度统计，由页面自己过滤。"""
        with self.lock:
            now = time.time()
            span = RANGES.get(rng)
            since = now - span if span else 0
            models, projects, rows = {}, {}, []
            for path, r in self.all_rows():
                if r['end'] < since:
                    continue
                tag = ' · Win' if path.startswith(WIN_USERS) else ''  # 项目名后面标出来自哪台系统
                start = r['start'] if r['start'] is not None and r['end'] > r['start'] else None
                rows.append([AGENT_INDEX[r['agent']],
                             round(start, 3) if start else None, round(r['end'], 3), r['out'],
                             models.setdefault(r['model'], len(models)),
                             projects.setdefault(r['project'] + tag, len(projects)),
                             r.get('reasoning') or 0,
                             round(r['ttft'], 2) if r.get('ttft') is not None else None,
                             r.get('inp') or 0, r.get('cread') or 0, r.get('cwrite') or 0])
            rows.sort(key=lambda x: x[2])
            return {'v': self.version, 'now': now, 'since': since or None,
                    'models': list(models), 'projects': list(projects), 'rows': rows}


AGENT_INDEX = {'claude': 0, 'codex': 1, 'antigravity': 2, 'dsh': 3}  # 与页面里的 AGENTS 顺序一致


# ---------- HTTP ----------

def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, ctype, code=200):
            data = body.encode('utf-8') if isinstance(body, str) else body
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/':
                return self.send(PAGE, 'text/html; charset=utf-8')
            if url.path == '/api/ping':
                return self.send('{"app":"ai-speed"}', 'application/json')
            if url.path == '/api/data':
                q = parse_qs(url.query)
                rng = q.get('range', ['24h'])[0]
                if q.get('min', [''])[0].isdigit():
                    store.min_tokens = int(q['min'][0])
                key = f"{store.version}|{rng}"
                # 时间窗口会滑动，所以带范围的查询每 30 秒强制刷新一次
                key += '' if rng == 'all' else f"|{int(time.time() // 30)}"
                if q.get('v', [''])[0] == key:
                    return self.send('{"unchanged":true}', 'application/json')
                data = store.query(rng)
                data['v'] = key
                return self.send(json.dumps(data, ensure_ascii=False, separators=(',', ':')),
                                 'application/json; charset=utf-8')
            self.send('not found', 'text/plain', 404)

    return Handler


def scanner(store):
    while True:
        try:
            store.scan()
        except Exception as e:  # 后台线程不能因为一个坏文件退出
            print('扫描出错:', e, file=sys.stderr)
        time.sleep(2)


# ---------- 置顶悬浮窗 ----------

PREFS_FILE = os.path.join(os.path.dirname(CACHE_FILE), 'float.json')
FLOAT_AGENTS = [('claude', 'Claude', '#e8875f'), ('codex', 'Codex', '#5b97ee'),
                ('antigravity', 'Antigravity', '#4cb8a8'), ('dsh', 'DeepSeek', '#d66fae')]
FLOAT_COLORS = {'bg': '#1b1b1a', 'border': '#36352f', 'text': '#ecebe7',
                'muted': '#8e8a82', 'faint': '#5c5a54', 'line': '#2c2b28'}
IDLE_AFTER = 180  # 最近一次请求超过这么多秒，大数字变灰


def xft_dpi():
    try:
        out = subprocess.run(['xrdb', '-query'], capture_output=True, text=True, timeout=2).stdout
        m = re.search(r'Xft\.dpi:\s*([\d.]+)', out)
        return float(m.group(1)) if m else 96.0
    except (OSError, subprocess.SubprocessError):
        return 96.0


class FloatWindow:
    """常驻屏幕角落的小窗：每个来源一行，大数字是最近一次请求的速度。

    左键拖动，双击打开详细面板，右键菜单可切换显示内容、透明度、退出。
    """

    def __init__(self, store, url):
        import tkinter as tk
        import tkinter.font as tkfont
        self.tk, self.store, self.url = tk, store, url
        self.prefs = self.load_prefs()
        store.min_tokens = self.prefs.get('min', store.min_tokens)
        self.root = root = tk.Tk()
        dpi = xft_dpi()
        root.tk.call('tk', 'scaling', dpi / 72)
        self.s = dpi / 96  # 高分屏下像素尺寸跟着放大
        root.title('Token 测速')
        try:
            root.attributes('-type', 'dock')  # 无边框、不进任务栏、窗口管理器保持在最上层
        except tk.TclError:
            root.overrideredirect(True)
        root.attributes('-topmost', True)
        root.attributes('-alpha', self.prefs['alpha'])

        fams = set(tkfont.families())
        fam = next((f for f in ('Noto Sans CJK SC', '思源黑体', 'Source Han Sans SC',
                                'WenQuanYi Micro Hei', 'DejaVu Sans') if f in fams), 'TkDefaultFont')
        self.f_big = (fam, 17, 'bold')
        self.f_name = (fam, 9, 'bold')
        self.f_small = (fam, 8)
        self.W = int(300 * self.s)
        self.cv = tk.Canvas(root, width=self.W, height=10, bg=FLOAT_COLORS['bg'], bd=0,
                            highlightthickness=1, highlightbackground=FLOAT_COLORS['border'],
                            cursor='fleur')
        self.cv.pack()

        self.menu = tk.Menu(root, tearoff=0)
        self.show = tk.StringVar(value=self.prefs['show'])
        self.alpha = tk.DoubleVar(value=self.prefs['alpha'])
        self.menu.add_command(label='打开详细面板', command=self.open_dashboard)
        self.menu.add_separator()
        for value, label in (('all', '显示全部'), ('claude', '只看 Claude'), ('codex', '只看 Codex'),
                             ('antigravity', '只看 Antigravity'), ('dsh', '只看 DeepSeek')):
            self.menu.add_radiobutton(label=label, value=value, variable=self.show, command=self.on_show)
        alpha_menu = tk.Menu(self.menu, tearoff=0)
        for v in (1.0, 0.92, 0.8, 0.65):
            alpha_menu.add_radiobutton(label=f'{int(v * 100)}%', value=v, variable=self.alpha,
                                       command=self.on_alpha)
        self.menu.add_cascade(label='不透明度', menu=alpha_menu)
        self.menu.add_separator()
        self.menu.add_command(label='退出', command=self.quit)

        self.cv.bind('<ButtonPress-1>', self.drag_start)
        self.cv.bind('<B1-Motion>', self.drag_move)
        self.cv.bind('<ButtonRelease-1>', lambda e: self.save_prefs())
        self.cv.bind('<Double-Button-1>', lambda e: self.open_dashboard())
        self.cv.bind('<Button-3>', lambda e: self.menu.tk_popup(e.x_root, e.y_root))

        x, y = self.prefs.get('x'), self.prefs.get('y')
        if x is None:
            x, y = root.winfo_screenwidth() - self.W - int(28 * self.s), int(80 * self.s)
        root.geometry(f'+{x}+{y}')
        self.refresh()

    # 设置
    @staticmethod
    def load_prefs():
        prefs = {'show': 'all', 'alpha': 0.92}
        try:
            with open(PREFS_FILE, encoding='utf-8') as f:
                prefs.update(json.load(f))
        except (OSError, ValueError):
            pass
        return prefs

    def save_prefs(self):
        self.prefs.update(x=self.root.winfo_x(), y=self.root.winfo_y(),
                          show=self.show.get(), alpha=self.alpha.get(), min=self.store.min_tokens)
        self.write_prefs()

    def write_prefs(self):
        try:
            os.makedirs(os.path.dirname(PREFS_FILE), exist_ok=True)
            with open(PREFS_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.prefs, f)
        except OSError:
            pass

    def on_show(self):
        self.save_prefs()
        self.draw()

    def on_alpha(self):
        self.root.attributes('-alpha', self.alpha.get())
        self.save_prefs()

    def drag_start(self, e):
        self.drag = (e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y())

    def drag_move(self, e):
        self.root.geometry(f'+{e.x_root - self.drag[0]}+{e.y_root - self.drag[1]}')

    def open_dashboard(self):
        threading.Thread(target=webbrowser.open, args=(self.url,), daemon=True).start()

    def quit(self):
        self.save_prefs()
        self.root.destroy()

    # 绘制
    def refresh(self):
        if self.prefs.get('min') != self.store.min_tokens:
            self.prefs['min'] = self.store.min_tokens
            self.write_prefs()
        self.draw()
        self.root.attributes('-topmost', True)
        self.root.after(2000, self.refresh)

    def draw(self):
        c, s, C = self.cv, self.s, FLOAT_COLORS
        agents = [a for a in FLOAT_AGENTS if self.show.get() in ('all', a[0])]
        row_h, pad = int(56 * s), int(12 * s)
        H = row_h * len(agents) + pad
        c.delete('all')
        c.configure(height=H)
        now = time.time()
        for i, (key, name, color) in enumerate(agents):
            top = pad // 2 + i * row_h
            if i:
                c.create_line(pad, top, self.W - pad, top, fill=C['line'])
            rows = self.store.latest(key)
            cy = top + row_h // 2
            c.create_oval(pad, cy - int(15 * s), pad + int(7 * s), cy - int(8 * s), fill=color, outline='')
            title = c.create_text(pad + int(13 * s), cy - int(12 * s), text=name, anchor='w',
                                  font=self.f_name, fill=C['text'])
            if not rows:
                c.create_text(pad + int(13 * s), cy + int(8 * s), text='暂无记录', anchor='w',
                              font=self.f_small, fill=C['faint'])
                continue
            last = rows[-1]
            idle = now - last['end'] > IDLE_AFTER
            tps = last['out'] / (last['end'] - last['start'])
            med = statistics.median(r['out'] / (r['end'] - r['start']) for r in rows)
            big = c.create_text(pad + int(12 * s), cy + int(9 * s), text=f'{tps:.1f}', anchor='w',
                                font=self.f_big, fill=C['muted'] if idle else color)
            x1 = c.bbox(big)[2]
            unit = c.create_text(x1 + int(4 * s), cy + int(12 * s), text='tok/s', anchor='w',
                                 font=self.f_small, fill=C['muted'])
            ttft = self.store.latest_ttft(key, 1)
            if ttft:
                # Claude / Antigravity 只有首块耗时，是首 token 的上限
                label = f"首块 ≤{ttft[0]:.1f}s" if key not in ('codex', 'dsh') else f"首token {ttft[0]:.1f}s"
                c.create_text(c.bbox(unit)[2] + int(8 * s), cy + int(12 * s), text=label,
                              anchor='w', font=self.f_small, fill=C['faint'])
            model = last['model'].replace('claude-', '')
            c.create_text(max(pad + int(68 * s), c.bbox(title)[2] + int(8 * s)), cy - int(12 * s),
                          text=f'{model} · 中位 {med:.0f} · {short_ago(now - last["end"])}',
                          anchor='w', font=self.f_small, fill=C['faint'])
            self.sparkline(rows, self.W - pad - int(92 * s), cy - int(2 * s),
                           self.W - pad, cy + int(20 * s), C['faint'] if idle else color)

    def sparkline(self, rows, x0, y0, x1, y1, color):
        vals = [r['out'] / (r['end'] - r['start']) for r in rows]
        if len(vals) < 2:
            return
        top = max(vals) * 1.1
        pts = []
        for i, v in enumerate(vals):
            pts += [x0 + (x1 - x0) * i / (len(vals) - 1), y1 - (y1 - y0) * v / top]
        self.cv.create_line(*pts, fill=color, width=max(1, round(1.4 * self.s)), smooth=True)
        self.cv.create_oval(pts[-2] - 2.5 * self.s, pts[-1] - 2.5 * self.s,
                            pts[-2] + 2.5 * self.s, pts[-1] + 2.5 * self.s, fill=color, outline='')

    def run(self):
        self.root.mainloop()


def short_ago(sec):
    if sec < 60:
        return f'{int(sec)} 秒前'
    if sec < 3600:
        return f'{int(sec // 60)} 分钟前'
    if sec < 86400:
        return f'{int(sec // 3600)} 小时前'
    return f'{int(sec // 86400)} 天前'


def main():
    ap = argparse.ArgumentParser(description='Claude Code + Codex + Antigravity + DeepSeek Harness 输出速度监控台')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--web', action='store_true', help='不要悬浮窗，直接打开浏览器面板')
    ap.add_argument('--no-browser', action='store_true', help='只启动服务（配合 --web）')
    a = ap.parse_args()

    url = f'http://127.0.0.1:{a.port}/'
    try:
        with urllib.request.urlopen(url + 'api/ping', timeout=1) as r:
            if b'ai-speed' in r.read():
                print('已经在运行：', url)
                if not a.no_browser:
                    webbrowser.open(url)
                return
    except OSError:
        pass

    store = Store()
    t0 = time.time()
    print('正在读取会话记录…（首次运行需要读完全部历史，之后有缓存）')
    store.scan()
    store.save(force=True)
    print(f'读取完成，用时 {time.time() - t0:.1f} 秒')
    threading.Thread(target=scanner, args=(store,), daemon=True).start()

    server = ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(store))
    print('详细面板：', url)
    try:
        if not a.web:
            try:
                win = FloatWindow(store, url)
            except Exception as e:  # 没有图形界面（如 SSH）时退回浏览器模式
                print('悬浮窗打不开，改用浏览器面板：', e, file=sys.stderr)
            else:
                threading.Thread(target=server.serve_forever, daemon=True).start()
                print('悬浮窗已启动：左键拖动，双击打开详细面板，右键菜单退出')
                win.run()
                return
        print('(Ctrl+C 退出)')
        if not a.no_browser:
            threading.Timer(0.3, webbrowser.open, args=(url,)).start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        store.save(force=True)


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Token 测速台</title>
<style>
:root {
  --bg: #f6f5f2; --panel: #ffffff; --panel-2: #faf9f7; --line: #e8e5df;
  --text: #1d1c1a; --muted: #77736b; --faint: #a7a299;
  --claude: #d9774f; --codex: #3f7fd9; --antigravity: #2a9a8a; --dsh: #b85590; --good: #2f9d6a;
  --u-cread: #5f9e96; --u-cwrite: #d29a35; --u-fresh: #c25b57; --u-think: #8b6cc9; --u-text: #4f9d74;
  --shadow: 0 1px 2px rgba(30,25,20,.04), 0 4px 16px rgba(30,25,20,.05);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #131312; --panel: #1c1c1a; --panel-2: #20201e; --line: #2e2d2a;
    --text: #ecebe7; --muted: #9b978f; --faint: #66635d;
    --claude: #e8875f; --codex: #5b97ee; --antigravity: #4cb8a8; --dsh: #d66fae; --good: #4cc08a;
    --u-cread: #6fb3aa; --u-cwrite: #e0ac4c; --u-fresh: #de726d; --u-think: #a487e0; --u-text: #62b98a;
    --shadow: 0 1px 2px rgba(0,0,0,.3), 0 6px 20px rgba(0,0,0,.25);
  }
}
:root[data-theme="dark"] {
  --bg: #131312; --panel: #1c1c1a; --panel-2: #20201e; --line: #2e2d2a;
  --text: #ecebe7; --muted: #9b978f; --faint: #66635d;
  --claude: #e8875f; --codex: #5b97ee; --antigravity: #4cb8a8; --dsh: #d66fae; --good: #4cc08a;
  --u-cread: #6fb3aa; --u-cwrite: #e0ac4c; --u-fresh: #de726d; --u-think: #a487e0; --u-text: #62b98a;
  --shadow: 0 1px 2px rgba(0,0,0,.3), 0 6px 20px rgba(0,0,0,.25);
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text); }
body {
  font: 14px/1.5 system-ui, -apple-system, "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
  -webkit-font-smoothing: antialiased;
}
.num, td.n, .stat b { font-variant-numeric: tabular-nums; }
.wrap { max-width: 1240px; margin: 0 auto; padding: 24px 24px 48px; }
header.top { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }
.brand { display: flex; align-items: baseline; gap: 12px; }
.brand h1 { font-size: 20px; margin: 0; letter-spacing: .02em; }
.live { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
.pulse { width: 8px; height: 8px; border-radius: 50%; background: var(--good); position: relative; }
.pulse::after { content: ""; position: absolute; inset: -4px; border-radius: 50%; border: 2px solid var(--good); opacity: 0; animation: ping 2s infinite; }
.live.off .pulse { background: var(--faint); } .live.off .pulse::after { display: none; }
@keyframes ping { 0% { transform: scale(.5); opacity: .7; } 100% { transform: scale(1.6); opacity: 0; } }
.controls { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
.seg { display: inline-flex; background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 3px; box-shadow: var(--shadow); }
.seg button, .select {
  appearance: none; border: 0; background: transparent; color: var(--muted); font: inherit; font-size: 13px;
  padding: 5px 11px; border-radius: 7px; cursor: pointer; white-space: nowrap;
}
.seg button:hover { color: var(--text); }
.seg button.on { background: var(--text); color: var(--bg); }
.select { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 7px 12px; box-shadow: var(--shadow); color: var(--text); }

.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-bottom: 16px; }
.card, .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 16px; box-shadow: var(--shadow); }
.card { padding: 20px 22px; position: relative; overflow: hidden; }
.card::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--c); }
.card-h { display: flex; align-items: center; gap: 10px; margin-bottom: 14px; }
.card-h b { font-size: 15px; }
.chip { font-size: 12px; color: var(--muted); background: var(--panel-2); border: 1px solid var(--line); border-radius: 999px; padding: 1px 9px; }
.card-h .ago { margin-left: auto; font-size: 12px; color: var(--faint); }
.hero { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; }
.big { display: flex; align-items: baseline; gap: 6px; }
.big .num { font-size: 48px; font-weight: 650; line-height: 1; letter-spacing: -.02em; color: var(--c); }
.big .unit { font-size: 14px; color: var(--muted); }
.bigsub { font-size: 12.5px; color: var(--muted); margin-top: 6px; }
.spark { width: 160px; height: 48px; flex-shrink: 0; }
.stats { display: grid; grid-template-columns: repeat(5, auto); justify-content: space-between; gap: 8px; margin-top: 18px; padding-top: 14px; border-top: 1px dashed var(--line); }
.stat span { display: block; font-size: 11.5px; color: var(--faint); }
.stat b { font-size: 16px; font-weight: 600; white-space: nowrap; }
.empty { color: var(--faint); padding: 26px 0 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 10px; margin-bottom: 14px; }
.tile { background: var(--panel-2); border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px; }
.tile span { display: block; font-size: 11.5px; color: var(--faint); }
.tile b { font-size: 19px; font-weight: 650; font-variant-numeric: tabular-nums; }
.tile small { font-size: 11.5px; color: var(--muted); margin-left: 4px; }
.tile i { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 5px; }
.seg.small button { padding: 3px 10px; font-size: 12px; }
.chart-wrap.short { height: 240px; }
.dots i { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 3px; }

.panel { padding: 18px 20px; margin-bottom: 16px; }
.panel-h { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }
.panel h2 { font-size: 14px; margin: 0; font-weight: 600; }
.panel-h .hint { font-size: 12px; color: var(--faint); }
.legend { display: flex; gap: 14px; font-size: 12px; color: var(--muted); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
.chart-wrap { position: relative; height: 300px; }
.chart-wrap canvas { width: 100%; height: 100%; display: block; }
.grid2 { display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; }
.grid2 .panel { margin-bottom: 16px; min-width: 0; }
.models-wrap { overflow-x: auto; }
.hist-wrap { position: relative; height: 230px; }
.hist-wrap canvas { width: 100%; height: 100%; display: block; }
.tip {
  position: absolute; pointer-events: none; background: var(--text); color: var(--bg); font-size: 12px; line-height: 1.55;
  padding: 7px 10px; border-radius: 8px; white-space: nowrap; opacity: 0; transition: opacity .1s; z-index: 2;
}
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { text-align: left; font-weight: 500; color: var(--faint); font-size: 12px; padding: 6px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
td { padding: 8px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
th.n, td.n { text-align: right; }
tbody tr:hover td { background: var(--panel-2); }
.tag { display: inline-flex; align-items: center; gap: 6px; }
.tag i { width: 8px; height: 8px; border-radius: 50%; background: var(--c); }
.muted { color: var(--muted); }
.bar { display: inline-flex; align-items: center; justify-content: flex-end; gap: 8px; }
.bar s { display: inline-block; height: 6px; border-radius: 3px; background: var(--c); opacity: .75; text-decoration: none; }
.table-wrap { max-height: 520px; overflow: auto; }
.table-wrap thead th { position: sticky; top: 0; background: var(--panel); }
footer { color: var(--faint); font-size: 12px; line-height: 1.7; margin-top: 8px; }
@media (max-width: 860px) {
  .wrap { padding: 16px 16px 40px; }
  .grid2 { grid-template-columns: 1fr; }
  .cards { grid-template-columns: 1fr; }
  .big .num { font-size: 40px; }
  .spark { width: 110px; }
  .stats { grid-template-columns: repeat(3, auto); }
  .table-wrap, .models-wrap { overflow-x: auto; }
}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="brand">
      <h1>Token 测速台</h1>
      <span class="live off" id="live"><span class="pulse"></span><span id="liveText">连接中…</span></span>
    </div>
    <div class="controls">
      <div class="seg" id="range">
        <button data-v="1h">1 小时</button><button data-v="24h">24 小时</button><button data-v="7d">7 天</button><button data-v="30d">30 天</button><button data-v="all">全部</button>
      </div>
      <div class="seg" id="agent">
        <button data-v="all">全部</button><button data-v="claude">Claude</button><button data-v="codex">Codex</button><button data-v="antigravity">Antigravity</button><button data-v="dsh">DeepSeek</button>
      </div>
      <select class="select" id="min" title="输出太短的请求主要是等待时间，算出来的速度不准">
        <option value="0">计入全部请求</option>
        <option value="50">忽略 &lt; 50 tokens</option>
        <option value="100">忽略 &lt; 100 tokens</option>
        <option value="300">忽略 &lt; 300 tokens</option>
        <option value="1000">只看 ≥ 1000 tokens</option>
      </select>
    </div>
  </header>

  <section class="cards" id="cards"></section>

  <section class="panel">
    <div class="panel-h">
      <h2>速度走势</h2>
      <div class="legend" id="legend"></div>
    </div>
    <div class="chart-wrap" id="chartWrap"><canvas id="chart"></canvas><div class="tip" id="tip"></div></div>
  </section>

  <section class="panel">
    <div class="panel-h">
      <h2>用量</h2>
      <div class="seg small" id="umode"><button data-v="in">输入</button><button data-v="out">输出</button></div>
    </div>
    <div class="tiles" id="tiles"></div>
    <div class="chart-wrap short" id="uchartWrap"><canvas id="uchart"></canvas><div class="tip" id="utip"></div></div>
    <div class="legend" id="ulegend" style="margin-top:10px"></div>
  </section>

  <section class="grid2">
    <div class="panel">
      <div class="panel-h"><h2>按模型用量</h2><span class="hint">命中率 = 缓存读取 ÷ 输入</span></div>
      <div class="models-wrap"><table id="umodels"></table></div>
    </div>
    <div class="panel">
      <div class="panel-h"><h2>按项目用量</h2><span class="hint">按输入排序，前 12 个</span></div>
      <div class="models-wrap"><table id="uprojects"></table></div>
    </div>
  </section>

  <section class="grid2">
    <div class="panel">
      <div class="panel-h"><h2>按模型速度</h2><span class="hint">加权 = 总输出 ÷ 总耗时</span></div>
      <div class="models-wrap"><table id="models"></table></div>
    </div>
    <div class="panel">
      <div class="panel-h"><h2>速度分布</h2><span class="hint">各自占比</span></div>
      <div class="hist-wrap"><canvas id="hist"></canvas></div>
    </div>
  </section>

  <section class="panel">
    <div class="panel-h"><h2>最近请求</h2><span class="hint" id="recentHint"></span></div>
    <div class="table-wrap"><table id="recent"></table></div>
  </section>

  <footer>
    每一次模型请求单独计算：速度 = 输出 tokens ÷（生成结束 − 请求发出）。输出包含思考/推理、正文和工具调用参数；
    耗时包含首 token 等待，不包含工具执行时间，所以比模型纯生成速度略低。<br>
    首 token：Codex 记录里有精确值，但每轮对话只记一次，显示在该轮第一次请求上；Claude Code 的记录没有首 token，
    只能算"首块"——从发出请求到第一块内容（常常是整段思考）写完，是首 token 的上限，所以标 ≤；Antigravity 同理，记的是思考结束后第一块可见内容出来的时间。
    DeepSeek Harness 记下了每个流式分片的到达时间，首 token 是精确值；同一条消息出现在续接/分叉的会话里只算一次。
    "忽略短请求"只影响速度统计；首 token 和用量统计包含全部请求。<br>
    输入 = 这次请求送进模型的全部上下文（含缓存）：缓存读取按折扣计费、速度也快；缓存写入是第一次放进缓存的部分；
    未缓存 = 既没命中也没写入缓存的部分。Claude 的思考 token、Codex 的推理 token 都已包含在输出里。<br>数据只从本机
    <code>~/.claude/projects</code>、<code>~/.codex/sessions</code>、<code>~/.gemini/antigravity/conversations</code> 与 <code>~/.dsh/sessions</code> 读取，不联网、不修改任何记录。
  </footer>
</div>

<script>
const AGENTS = [
  { key: 'claude', name: 'Claude Code', css: '--claude' },
  { key: 'codex', name: 'Codex', css: '--codex' },
  { key: 'antigravity', name: 'Antigravity', css: '--antigravity' },
  { key: 'dsh', name: 'DeepSeek Harness', css: '--dsh' },
];
const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { return localStorage.getItem('ai-speed:' + k) ?? d; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem('ai-speed:' + k, v); } catch (e) {} },
};
const state = {
  range: store.get('range', '24h'), agent: store.get('agent', 'all'), min: store.get('min', '100'),
  umode: store.get('umode', 'in'),
  v: '', data: null, lastOk: 0, all: [], rows: [],
};

function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
function color(css) { return getComputedStyle(document.documentElement).getPropertyValue(css).trim(); }
function fmt(n, d = 1) { return n == null || !isFinite(n) ? '—' : n.toFixed(d); }
function fmtInt(n) { return n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : n >= 1e6 ? (n / 1e6).toFixed(2) + 'M' : n >= 1e4 ? (n / 1e3).toFixed(1) + 'k' : String(n); }
function pct(a, b) { return b ? (a / b * 100).toFixed(a / b > .995 && a < b ? 1 : 0) + '%' : '—'; }
function quant(sorted, p) {
  if (!sorted.length) return NaN;
  const k = (sorted.length - 1) * p, lo = Math.floor(k), hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (k - lo);
}
function ago(t) {
  const s = Math.max(0, Date.now() / 1000 - t);
  if (s < 60) return Math.floor(s) + ' 秒前';
  if (s < 3600) return Math.floor(s / 60) + ' 分钟前';
  if (s < 86400) return Math.floor(s / 3600) + ' 小时前';
  return Math.floor(s / 86400) + ' 天前';
}
function clock(t, withDate) {
  const d = new Date(t * 1000), p = (x) => String(x).padStart(2, '0');
  const hm = `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
  return withDate ? `${p(d.getMonth() + 1)}-${p(d.getDate())} ${hm}` : hm;
}
// Claude 只有"首块"耗时（首 token 的上限），所以加 ≤ 区分
function fmtTtft(v, agent) {
  if (v == null || v < 0 || !isFinite(v)) return '—';
  return (!EXACT_TTFT.has(agent) ? '≤' : '') + v.toFixed(v < 10 ? 1 : 0) + ' 秒';
}
function ttftMedian(agent, model) {
  const vs = state.all.filter((r) => r.ttft != null && r.agent === agent && (!model || r.model === model)).map((r) => r.ttft).sort((a, b) => a - b);
  return vs.length ? quant(vs, .5) : NaN;
}
const EXACT_TTFT = new Set(['codex', 'dsh']);  // 其余只有"首块"，是首 token 的上限
const TTFT_LABEL = { claude: '首块中位', codex: '首 token 中位', antigravity: '首块中位', dsh: '首 token 中位' };
function summarize(rows) {
  const tps = rows.map((r) => r.tps).sort((a, b) => a - b);
  const out = rows.reduce((s, r) => s + r.out, 0), dur = rows.reduce((s, r) => s + r.dur, 0);
  return { n: rows.length, out, weighted: dur ? out / dur : NaN, med: quant(tps, .5), p10: quant(tps, .1), p90: quant(tps, .9), p99: quant(tps, .99) };
}

// ---------- 控件 ----------
function bindSeg(id, key) {
  const el = $(id);
  const paint = () => el.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === state[key]));
  el.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    state[key] = b.dataset.v; store.set(key, state[key]); paint();
    if (key === 'range') { state.v = ''; load(); } else if (key === 'umode') renderUsageChart(); else render();
  });
  paint();
}
bindSeg('range', 'range');
bindSeg('agent', 'agent');
$('min').value = state.min;
$('min').addEventListener('change', (e) => { state.min = e.target.value; store.set('min', state.min); applyMin(); render(); });
bindSeg('umode', 'umode');

// ---------- 数据 ----------
async function load() {
  try {
    const res = await fetch(`/api/data?range=${state.range}&min=${state.min}&v=${encodeURIComponent(state.v)}`);
    const data = await res.json();
    state.lastOk = Date.now();
    if (!data.unchanged) {
      state.v = data.v; state.data = data;
      state.all = data.rows.map(([a, start, end, out, mi, pi, rs, tt, inp, cread, cwrite]) => ({
        agent: AGENTS[a].key, start, end, out, dur: start == null ? NaN : end - start,
        tps: start == null ? NaN : out / (end - start),
        model: data.models[mi], project: data.projects[pi], reasoning: rs, ttft: tt, inp, cread, cwrite,
      }));
      applyMin();
      render();
    } else {
      renderTimes();
    }
  } catch (e) { /* 服务停了：状态灯会变灰 */ }
  renderLive();
}
function renderLive() {
  const ok = Date.now() - state.lastOk < 10000;
  $('live').classList.toggle('off', !ok);
  $('liveText').textContent = ok ? '实时 · 每 3 秒刷新' : '已断开，请确认脚本还在运行';
}
// 速度统计只用能算出耗时、且输出够长的请求；用量统计用全部请求
function applyMin() { state.rows = state.all.filter((r) => r.start != null && r.out >= +state.min); }
function visibleRows() { return state.agent === 'all' ? state.rows : state.rows.filter((r) => r.agent === state.agent); }
function visibleAll() { return state.agent === 'all' ? state.all : state.all.filter((r) => r.agent === state.agent); }
function activeAgents() { return AGENTS.filter((a) => state.agent === 'all' || a.key === state.agent); }

// ---------- 渲染 ----------
function render() {
  renderCards(); renderChart(); renderUsage(); renderModels(); renderHist(); renderRecent(); renderLegend();
}
function renderTimes() {
  document.querySelectorAll('[data-ago]').forEach((el) => { el.textContent = ago(+el.dataset.ago); });
}

function sparkSVG(rows, css) {
  const pts = rows.slice(-40);
  if (pts.length < 2) return '<svg class="spark"></svg>';
  const vals = pts.map((r) => r.tps), max = Math.max(...vals) * 1.1, W = 160, H = 48;
  const xy = vals.map((v, i) => [i / (vals.length - 1) * W, H - 4 - v / max * (H - 8)]);
  const d = xy.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join(' ');
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <path d="${d} L${W} ${H} L0 ${H} Z" fill="var(${css})" opacity=".10"/>
    <path d="${d}" fill="none" stroke="var(${css})" stroke-width="1.8" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>
    <circle cx="${xy.at(-1)[0]}" cy="${xy.at(-1)[1]}" r="2.8" fill="var(${css})"/></svg>`;
}
function renderCards() {
  $('cards').innerHTML = activeAgents().map((a) => {
    const rows = state.rows.filter((r) => r.agent === a.key);
    const head = `<div class="card-h"><b>${a.name}</b>${rows.length ? `<span class="chip">${esc(rows.at(-1).model)}</span>` : ''}
      ${rows.length ? `<span class="ago" data-ago="${rows.at(-1).end}">${ago(rows.at(-1).end)}</span>` : ''}</div>`;
    if (!rows.length) return `<div class="card" style="--c:var(${a.css})">${head}<div class="empty">这个时间范围内没有记录</div></div>`;
    const last = rows.at(-1), s = summarize(rows);
    return `<div class="card" style="--c:var(${a.css})">${head}
      <div class="hero">
        <div>
          <div class="big"><span class="num">${fmt(last.tps)}</span><span class="unit">tok/s</span></div>
          <div class="bigsub">最近一次 · ${last.out.toLocaleString()} tokens / ${fmt(last.dur)} 秒 · ${esc(last.project)}</div>
        </div>${sparkSVG(rows, a.css)}
      </div>
      <div class="stats">
        <div class="stat"><span>中位数</span><b>${fmt(s.med)}</b></div>
        <div class="stat"><span>加权平均</span><b>${fmt(s.weighted)}</b></div>
        <div class="stat"><span>P10 – P90</span><b>${fmt(s.p10, 0)}–${fmt(s.p90, 0)}</b></div>
        <div class="stat"><span>${TTFT_LABEL[a.key]}</span><b>${fmtTtft(ttftMedian(a.key), a.key)}</b></div>
        <div class="stat"><span>请求 / 输出</span><b>${s.n.toLocaleString()} / ${fmtInt(s.out)}</b></div>
      </div></div>`;
  }).join('');
}
function renderLegend() {
  $('legend').innerHTML = activeAgents().map((a) => `<span><i style="background:var(${a.css})"></i>${a.name}</span>`).join('')
    + '<span class="muted">点 = 单次请求 · 线 = 滚动中位数</span>';
}

function setupCanvas(cv) {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, W: r.width, H: r.height };
}
function niceStep(max, n) {
  const raw = max / n, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
}
function rollingMedian(vals, w) {
  const h = Math.floor(w / 2);
  return vals.map((_, i) => {
    const s = vals.slice(Math.max(0, i - h), i + h + 1).sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  });
}

let chartPts = [], chartGeom = null;
function renderChart() {
  const cv = $('chart'), { ctx, W, H } = setupCanvas(cv);
  const rows = visibleRows();
  const pad = { l: 44, r: 14, t: 10, b: 26 };
  const ink = color('--faint'), line = color('--line');
  ctx.clearRect(0, 0, W, H);
  chartPts = [];
  if (!rows.length) {
    ctx.fillStyle = ink; ctx.font = '13px system-ui'; ctx.textAlign = 'center';
    ctx.fillText('这个时间范围内没有记录', W / 2, H / 2); return;
  }
  const now = state.data.now;
  const x0 = state.data.since ?? rows[0].end, x1 = Math.max(now, rows.at(-1).end);
  const yMax = Math.max(20, summarize(rows).p99 * 1.12);
  const step = niceStep(yMax, 4);
  const X = (t) => pad.l + (t - x0) / Math.max(1, x1 - x0) * (W - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - Math.min(v, yMax) / yMax) * (H - pad.t - pad.b);
  chartGeom = { X, Y };

  ctx.font = '11px system-ui'; ctx.fillStyle = ink; ctx.strokeStyle = line; ctx.lineWidth = 1;
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let v = 0; v <= yMax; v += step) {
    const y = Math.round(Y(v)) + .5;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(String(Math.round(v)), pad.l - 8, y);
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const span = x1 - x0, ticks = Math.max(2, Math.floor((W - pad.l - pad.r) / 110));
  for (let i = 0; i <= ticks; i++) {
    const t = x0 + span * i / ticks, d = new Date(t * 1000), p = (x) => String(x).padStart(2, '0');
    const label = span > 2 * 86400 ? `${p(d.getMonth() + 1)}-${p(d.getDate())}` : `${p(d.getHours())}:${p(d.getMinutes())}`;
    ctx.fillText(label, Math.min(W - pad.r - 14, Math.max(pad.l + 14, X(t))), H - pad.b + 8);
  }

  for (const a of activeAgents()) {
    const rs = rows.filter((r) => r.agent === a.key);
    if (!rs.length) continue;
    const c = color(a.css);
    const radius = rs.length > 3000 ? 1.6 : rs.length > 600 ? 2.2 : 3;
    ctx.fillStyle = c; ctx.globalAlpha = rs.length > 3000 ? .22 : .38;
    for (const r of rs) {
      const x = X(r.end), y = Y(r.tps);
      ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2); ctx.fill();
      chartPts.push({ x, y, r, a });
    }
    ctx.globalAlpha = 1;
    if (rs.length >= 5) {
      const w = rs.length > 2000 ? 61 : rs.length > 400 ? 25 : rs.length > 60 ? 11 : 5;
      const med = rollingMedian(rs.map((r) => r.tps), w);
      ctx.strokeStyle = c; ctx.lineWidth = 2.2; ctx.lineJoin = 'round';
      ctx.beginPath();
      let lastX = -1e9, prevT = null;
      rs.forEach((r, i) => {
        const x = X(r.end), y = Y(med[i]);
        const gap = prevT != null && r.end - prevT > Math.max(1800, span / 30);  // 长时间空白处断开
        if (i === 0 || gap) ctx.moveTo(x, y); else if (x - lastX > .5 || i === rs.length - 1) ctx.lineTo(x, y);
        lastX = x; prevT = r.end;
      });
      ctx.stroke();
    }
  }
}
$('chartWrap').addEventListener('mousemove', (e) => {
  const tip = $('tip'), rect = $('chart').getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let best = null, bd = 144;
  for (const p of chartPts) { const d = (p.x - mx) ** 2 + (p.y - my) ** 2; if (d < bd) { bd = d; best = p; } }
  if (!best) { tip.style.opacity = 0; return; }
  const r = best.r;
  tip.innerHTML = `<b>${fmt(r.tps)} tok/s</b> · ${best.a.name}<br>${esc(r.model)} · ${esc(r.project)}<br>${r.out.toLocaleString()} tokens / ${fmt(r.dur)} 秒 · ${clock(r.end, true)}`
    + (r.ttft >= 0 ? `<br>${!EXACT_TTFT.has(r.agent) ? '首块' : '首 token'} ${fmtTtft(r.ttft, r.agent)}` : '');
  tip.style.opacity = 1;
  const tw = tip.offsetWidth;
  tip.style.left = Math.min(rect.width - tw - 4, Math.max(4, best.x + 12)) + 'px';
  tip.style.top = Math.max(4, best.y - 70) + 'px';
});
$('chartWrap').addEventListener('mouseleave', () => { $('tip').style.opacity = 0; });

function renderModels() {
  const groups = new Map();
  for (const r of visibleRows()) {
    const k = r.agent + '|' + r.model;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  }
  const list = [...groups.entries()].map(([k, rs]) => ({ a: AGENTS.find((x) => x.key === k.split('|')[0]), model: rs[0].model, s: summarize(rs) }))
    .sort((x, y) => y.s.out - x.s.out);
  if (!list.length) { $('models').innerHTML = '<tr><td class="muted">没有记录</td></tr>'; return; }
  $('models').innerHTML = `<thead><tr><th>模型</th><th class="n">请求</th><th class="n">输出</th><th class="n">加权</th><th class="n">中位</th><th class="n">P10–P90</th><th class="n">首 token</th></tr></thead><tbody>`
    + list.map(({ a, model, s }) => `<tr><td><span class="tag" style="--c:var(${a.css})"><i></i>${esc(model)}</span></td>
      <td class="n">${s.n.toLocaleString()}</td><td class="n">${fmtInt(s.out)}</td><td class="n"><b>${fmt(s.weighted)}</b></td>
      <td class="n">${fmt(s.med)}</td><td class="n muted">${fmt(s.p10, 0)}–${fmt(s.p90, 0)}</td>
      <td class="n">${fmtTtft(ttftMedian(a.key, model), a.key)}</td></tr>`).join('') + '</tbody>';
}

function renderHist() {
  const cv = $('hist'), { ctx, W, H } = setupCanvas(cv);
  const rows = visibleRows(), ink = color('--faint'), line = color('--line');
  ctx.clearRect(0, 0, W, H);
  if (!rows.length) return;
  const pad = { l: 34, r: 10, t: 8, b: 24 };
  const xMax = Math.max(40, summarize(rows).p99 * 1.05);
  const bw = niceStep(xMax, 14), nb = Math.ceil(xMax / bw);
  const series = activeAgents().map((a) => {
    const rs = rows.filter((r) => r.agent === a.key), bins = new Array(nb).fill(0);
    rs.forEach((r) => { bins[Math.min(nb - 1, Math.floor(r.tps / bw))]++; });
    return { a, bins: bins.map((b) => rs.length ? b / rs.length : 0), n: rs.length };
  }).filter((s) => s.n);
  const yMax = Math.max(.05, ...series.flatMap((s) => s.bins)) * 1.1;
  const X = (v) => pad.l + v / (nb * bw) * (W - pad.l - pad.r), Y = (f) => pad.t + (1 - f / yMax) * (H - pad.t - pad.b);
  ctx.font = '11px system-ui'; ctx.fillStyle = ink; ctx.strokeStyle = line; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  const ys = niceStep(yMax, 3);
  for (let f = 0; f <= yMax; f += ys) {
    const y = Math.round(Y(f)) + .5;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(Math.round(f * 100) + '%', pad.l - 6, y);
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const lstep = Math.max(1, Math.ceil(nb / Math.floor((W - pad.l) / 44)));
  for (let i = 0; i <= nb; i += lstep) ctx.fillText(String(Math.round(i * bw)), X(i * bw), H - pad.b + 7);
  const gw = (X(bw) - X(0)) - 2, each = gw / series.length;
  series.forEach((s, si) => {
    ctx.fillStyle = color(s.a.css); ctx.globalAlpha = .85;
    s.bins.forEach((f, i) => {
      if (!f) return;
      const x = X(i * bw) + 1 + si * each, y = Y(f);
      ctx.beginPath(); ctx.roundRect(x, y, Math.max(1, each - 1), Y(0) - y, [3, 3, 0, 0]); ctx.fill();
    });
  });
  ctx.globalAlpha = 1;
}

// ---------- 用量 ----------
const UPARTS = {
  in: [{ k: 'cread', name: '缓存读取', css: '--u-cread' }, { k: 'cwrite', name: '缓存写入', css: '--u-cwrite' }, { k: 'fresh', name: '未缓存', css: '--u-fresh' }],
  out: [{ k: 'reasoning', name: '思考 / 推理', css: '--u-think' }, { k: 'text', name: '正文与工具调用', css: '--u-text' }],
};
function part(r, k) {
  if (k === 'fresh') return Math.max(0, r.inp - r.cread - r.cwrite);
  if (k === 'text') return Math.max(0, r.out - r.reasoning);
  return r[k];
}
function usageSum(rows) {
  const t = { n: rows.length, inp: 0, cread: 0, cwrite: 0, out: 0, reasoning: 0 };
  for (const r of rows) { t.inp += r.inp; t.cread += r.cread; t.cwrite += r.cwrite; t.out += r.out; t.reasoning += r.reasoning; }
  t.fresh = Math.max(0, t.inp - t.cread - t.cwrite);
  return t;
}
function renderUsage() {
  const rows = visibleAll(), t = usageSum(rows);
  const tile = (label, val, sub, css) => `<div class="tile"><span>${css ? `<i style="background:var(${css})"></i>` : ''}${label}</span><b>${val}</b>${sub ? `<small>${sub}</small>` : ''}</div>`;
  $('tiles').innerHTML = [
    tile('请求', t.n.toLocaleString()),
    tile('输入合计', fmtInt(t.inp)),
    tile('缓存读取', fmtInt(t.cread), pct(t.cread, t.inp), '--u-cread'),
    tile('缓存写入', fmtInt(t.cwrite), pct(t.cwrite, t.inp), '--u-cwrite'),
    tile('未缓存', fmtInt(t.fresh), pct(t.fresh, t.inp), '--u-fresh'),
    tile('输出合计', fmtInt(t.out)),
    tile('其中思考/推理', fmtInt(t.reasoning), pct(t.reasoning, t.out), '--u-think'),
    tile('平均每次输入', fmtInt(Math.round(t.n ? t.inp / t.n : 0)), '上下文'),
  ].join('');
  renderUsageChart();
  renderUsageTable('umodels', rows, (r) => r.agent + '|' + r.model, (k, rs) => {
    const a = AGENTS.find((x) => x.key === rs[0].agent);
    return `<span class="tag" style="--c:var(${a.css})"><i></i>${esc(rs[0].model)}</span>`;
  }, '模型', 50);
  renderUsageTable('uprojects', rows, (r) => r.project, (k, rs) => {
    const ags = AGENTS.filter((a) => rs.some((r) => r.agent === a.key));
    return `<span class="dots">${ags.map((a) => `<i style="background:var(${a.css})"></i>`).join('')}</span>${esc(k || '—')}`;
  }, '项目', 12);
}
function renderUsageTable(id, rows, keyOf, label, title, limit) {
  const groups = new Map();
  for (const r of rows) { const k = keyOf(r); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); }
  const list = [...groups.entries()].map(([k, rs]) => ({ k, rs, t: usageSum(rs) })).sort((x, y) => y.t.inp - x.t.inp).slice(0, limit);
  if (!list.length) { $(id).innerHTML = '<tr><td class="muted">没有记录</td></tr>'; return; }
  $(id).innerHTML = `<thead><tr><th>${title}</th><th class="n">请求</th><th class="n">输入</th><th class="n">命中率</th><th class="n">缓存写入</th><th class="n">输出</th><th class="n">思考</th><th class="n">平均输入</th></tr></thead><tbody>`
    + list.map(({ k, rs, t }) => `<tr><td>${label(k, rs)}</td><td class="n">${t.n.toLocaleString()}</td>
      <td class="n"><b>${fmtInt(t.inp)}</b></td><td class="n">${pct(t.cread, t.inp)}</td><td class="n muted">${fmtInt(t.cwrite)}</td>
      <td class="n"><b>${fmtInt(t.out)}</b></td><td class="n muted">${fmtInt(t.reasoning)}</td><td class="n muted">${fmtInt(Math.round(t.inp / t.n))}</td></tr>`).join('') + '</tbody>';
}

// 按时间分桶：范围越大桶越宽，按本地时间对齐
const BUCKET = { '1h': 120, '24h': 3600, '7d': 6 * 3600, '30d': 86400, all: 86400 };
function bucketOf(t, size) {
  const d = new Date(t * 1000);
  if (size >= 3600) {
    d.setMinutes(0, 0, 0);
    if (size >= 86400) d.setHours(0); else d.setHours(Math.floor(d.getHours() / (size / 3600)) * (size / 3600));
    return d.getTime() / 1000;
  }
  return Math.floor(t / size) * size;
}
let ubars = [], ugeom = null;
function renderUsageChart() {
  const cv = $('uchart'), { ctx, W, H } = setupCanvas(cv);
  const rows = visibleAll(), parts = UPARTS[state.umode], size = BUCKET[state.range];
  const ink = color('--faint'), line = color('--line');
  ctx.clearRect(0, 0, W, H);
  ubars = [];
  $('ulegend').innerHTML = parts.map((p) => `<span><i style="background:var(${p.css})"></i>${p.name}</span>`).join('');
  if (!rows.length) {
    ctx.fillStyle = ink; ctx.font = '13px system-ui'; ctx.textAlign = 'center';
    ctx.fillText('这个时间范围内没有记录', W / 2, H / 2); return;
  }
  const b0 = bucketOf(state.data.since ?? rows[0].end, size), b1 = bucketOf(state.data.now, size);
  const buckets = new Map();
  for (let b = b0; b <= b1; ) {
    buckets.set(b, { t: b, n: 0, v: parts.map(() => 0) });
    // 夏令时结束那天同一个钟点出现两次，取整会回到原处，要多跳一格防止死循环
    let next = bucketOf(b + size * 1.5, size);
    for (let k = 2.5; next <= b; k++) next = bucketOf(b + size * k, size);
    b = next;
  }
  for (const r of rows) {
    const bk = buckets.get(bucketOf(r.end, size)); if (!bk) continue;
    bk.n++; parts.forEach((p, i) => { bk.v[i] += part(r, p.k); });
  }
  const list = [...buckets.values()];
  const yMax = Math.max(1, ...list.map((b) => b.v.reduce((a, x) => a + x, 0))) * 1.08;
  const pad = { l: 52, r: 10, t: 10, b: 26 };
  const bw = (W - pad.l - pad.r) / list.length;
  const Y = (v) => pad.t + (1 - v / yMax) * (H - pad.t - pad.b);
  ctx.font = '11px system-ui'; ctx.fillStyle = ink; ctx.strokeStyle = line; ctx.lineWidth = 1;
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  const step = niceStep(yMax, 4);
  for (let v = 0; v <= yMax; v += step) {
    const y = Math.round(Y(v)) + .5;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(fmtInt(Math.round(v)), pad.l - 8, y);
  }
  const p2 = (x) => String(x).padStart(2, '0');
  const label = (t) => { const d = new Date(t * 1000); return size >= 86400 ? `${p2(d.getMonth() + 1)}-${p2(d.getDate())}` : `${size >= 6 * 3600 ? p2(d.getMonth() + 1) + '-' + p2(d.getDate()) + ' ' : ''}${p2(d.getHours())}:${p2(d.getMinutes())}`; };
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const every = Math.max(1, Math.ceil(list.length / Math.floor((W - pad.l) / (size >= 6 * 3600 && size < 86400 ? 96 : 60))));
  const colors = parts.map((p) => color(p.css));
  list.forEach((b, i) => {
    const x = pad.l + i * bw, w = Math.max(1, bw - Math.max(1, bw * .22));
    let acc = 0;
    b.v.forEach((v, k) => {
      if (!v) return;
      const y0 = Y(acc), y1 = Y(acc + v);
      ctx.fillStyle = colors[k]; ctx.fillRect(x + (bw - w) / 2, y1, w, y0 - y1);
      acc += v;
    });
    ubars.push({ x, w: bw, b });
    if (i % every === 0) { ctx.fillStyle = ink; ctx.fillText(label(b.t), x + bw / 2, H - pad.b + 8); }
  });
  ugeom = { label };
}
$('uchartWrap').addEventListener('mousemove', (e) => {
  const tip = $('utip'), rect = $('uchart').getBoundingClientRect(), mx = e.clientX - rect.left;
  const hit = ubars.find((u) => mx >= u.x && mx < u.x + u.w);
  if (!hit || !hit.b.n) { tip.style.opacity = 0; return; }
  const parts = UPARTS[state.umode], total = hit.b.v.reduce((a, x) => a + x, 0);
  tip.innerHTML = `<b>${ugeom.label(hit.b.t)}</b> · ${hit.b.n} 次请求<br>`
    + parts.map((p, i) => `${p.name} ${fmtInt(hit.b.v[i])} (${pct(hit.b.v[i], total)})`).join('<br>')
    + `<br>合计 ${fmtInt(total)}`;
  tip.style.opacity = 1;
  tip.style.left = Math.min(rect.width - tip.offsetWidth - 4, Math.max(4, hit.x + hit.w + 8)) + 'px';
  tip.style.top = '8px';
});
$('uchartWrap').addEventListener('mouseleave', () => { $('utip').style.opacity = 0; });

function renderRecent() {
  const rows = visibleAll().slice(-150).reverse();
  $('recentHint').textContent = rows.length ? `显示最近 ${rows.length} 条（含短请求）` : '';
  if (!rows.length) { $('recent').innerHTML = '<tr><td class="muted">没有记录</td></tr>'; return; }
  const ref = Math.max(1, ...rows.filter((r) => r.out >= +state.min && isFinite(r.tps)).map((r) => r.tps));
  const withDate = rows[0].end - rows.at(-1).end > 20 * 3600 || new Date(rows[0].end * 1000).toDateString() !== new Date().toDateString();
  $('recent').innerHTML = `<thead><tr><th>时间</th><th>来源</th><th>模型</th><th>项目</th><th class="n">输入</th><th class="n">命中</th><th class="n">输出</th><th class="n" title="Codex 为精确值（每轮一次）；Claude 为首块耗时，是上限">首 token</th><th class="n">耗时</th><th class="n">速度 tok/s</th></tr></thead><tbody>`
    + rows.map((r) => {
      const a = AGENTS.find((x) => x.key === r.agent);
      const reason = r.reasoning > 0 ? ` <span class="muted">(思考 ${r.reasoning.toLocaleString()})</span>` : '';
      const counted = r.out >= +state.min && isFinite(r.tps);
      const speed = !isFinite(r.tps) ? '<span class="muted">—</span>'
        : counted ? `<span class="bar"><s style="width:${Math.max(2, Math.min(1, r.tps / ref) * 90).toFixed(0)}px"></s><b>${fmt(r.tps)}</b></span>`
        : `<span class="muted" title="输出太短，不计入速度统计">${fmt(r.tps)}</span>`;
      return `<tr style="--c:var(${a.css})"><td class="muted">${clock(r.end, withDate)}</td>
        <td><span class="tag"><i></i>${a.name}</span></td><td>${esc(r.model)}</td><td class="muted">${esc(r.project)}</td>
        <td class="n">${r.inp.toLocaleString()}</td><td class="n muted">${pct(r.cread, r.inp)}</td>
        <td class="n">${r.out.toLocaleString()}${reason}</td><td class="n muted">${fmtTtft(r.ttft, r.agent)}</td><td class="n">${fmt(r.dur)} 秒</td>
        <td class="n">${speed}</td></tr>`;
    }).join('') + '</tbody>';
}

let resizeTimer;
window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { renderChart(); renderHist(); renderUsageChart(); }, 120); });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { renderChart(); renderHist(); renderUsageChart(); });
load();
setInterval(load, 3000);
setInterval(() => { renderTimes(); renderLive(); }, 1000);
</script>
</body>
</html>
'''

if __name__ == '__main__':
    main()
