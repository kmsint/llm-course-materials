// Core arithmetic of the context-cost demo. No DOM here: the page (index.html)
// draws it, and the node check script loads the same file.
// Prices, TTL and sizes are the ones the course text states (lessons 12.6 and
// 17.2/17.3); everything else is a toy parameter and is captioned as such.
(function (root) {
  const PRICE = { plain: 1, read: 0.1, write: 1.25 }; // lesson 12.6
  const TTL_MIN = 5;                                    // lesson 12.6

  // ---------- chat (lesson 1.2): no cache, the model rereads everything ----------
  // One reply: the model emits r tokens one by one; token j (0-based) reads
  // the context that existed before the reply plus the j tokens already written.
  function replyReads(ctxBefore, r) {
    let s = 0;
    for (let j = 0; j < r; j++) s += ctxBefore + j;
    return s;
  }
  // Brute force over a chat of m turns: your message u tokens, the reply r tokens.
  function chatReads(u, r, m) {
    let total = 0, ctx = 0;
    const perTurn = [];
    for (let i = 0; i < m; i++) {
      ctx += u;
      const reads = replyReads(ctx, r);
      perTurn.push(reads);
      total += reads;
      ctx += r;
    }
    return { total, perTurn, written: m * (u + r) };
  }
  // Closed form of the same sum.
  function chatReadsClosed(u, r, m) {
    return m * r * u + r * (u + r) * m * (m - 1) / 2 + m * r * (r - 1) / 2;
  }
  // The same n turns split into c separate chats ("new task - new chat").
  function splitSizes(n, c) {
    const base = Math.floor(n / c), extra = n % c;
    return Array.from({ length: c }, (_, i) => base + (i < extra ? 1 : 0));
  }
  function chatsReads(u, r, n, c) {
    return splitSizes(n, c).reduce((s, m) => s + chatReads(u, r, m).total, 0);
  }

  // ---------- agent (lessons 12.6, 17.2, 17.3): prompt blocks and a prefix cache ----------
  // A prompt is an array of blocks {id, ver, size}. Two blocks are the same
  // text when id and ver match. Toy rule: the cache matches whole blocks, the
  // first differing block and everything right of it is recomputed.
  function commonPrefixTokens(a, b) {
    let n = 0;
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      if (a[i].id === b[i].id && a[i].ver === b[i].ver && a[i].size === b[i].size) n += a[i].size;
      else break;
    }
    return n;
  }
  const sum = blocks => blocks.reduce((s, b) => s + b.size, 0);

  // cfg: { system, task, cache, summary, subSummary, dateSize,
  //        steps: [{add, pause, tools, date, sub, compact}] }
  // pause: minutes before the step; tools: the tool description changed before it;
  // date: a date line sits at the very start of the prompt; sub: the step is done by
  // a subagent; compact: the history is summarised before the step.
  function simulate(cfg) {
    const P = cfg.prices || PRICE;
    const ttl = cfg.ttl == null ? TTL_MIN : cfg.ttl;
    const useCache = cfg.cache !== false;
    let history = [{ id: 'task', ver: 0, size: cfg.task }];
    let toolsVer = 0, t = 0, cached = null, lastT = 0;
    const rows = [];
    let costCache = 0, costPlain = 0, readTotal = 0;

    // one model call over a given prompt; updates the cache state
    function call(blocks) {
      const total = sum(blocks);
      let matched = 0, warm = false;
      if (useCache && cached && t - lastT <= ttl) { warm = true; matched = commonPrefixTokens(cached, blocks); }
      const cost = useCache ? matched * P.read + (total - matched) * P.write : total * P.plain;
      if (useCache) { cached = blocks; lastT = t; }
      return { total, matched, warm, cost, plain: total * P.plain };
    }

    cfg.steps.forEach((s, i) => {
      t += s.pause || 0;
      if (s.tools) toolsVer++;
      const system = { id: 'system', ver: toolsVer, size: cfg.system };
      const head = s.date ? [{ id: 'date', ver: i, size: cfg.dateSize == null ? 20 : cfg.dateSize }, system] : [system];
      let extra = 0, extraPlain = 0, extraRead = 0, note = '';
      if (s.compact && i > 0) {
        // the summariser reads the whole current context, then history becomes the summary
        const c = call([...head, ...history]);
        extra += c.cost; extraPlain += c.plain; extraRead += c.total;
        history = [{ id: 'sum' + i, ver: 0, size: cfg.summary }];
        note = 'compact';
      }
      const r = call([...head, ...history]);
      let subCost = 0, subPlain = 0, subRead = 0;
      if (s.sub) {
        // the subagent starts from a fresh context: system prompt plus what the step brings
        subRead = cfg.system + s.add;
        subPlain = subRead * P.plain;
        subCost = useCache ? subRead * P.write : subPlain;
        history = [...history, { id: 'sub' + i, ver: 0, size: cfg.subSummary }];
      } else {
        history = [...history, { id: 'h' + i, ver: 0, size: s.add }];
      }
      const cost = r.cost + extra + subCost;
      const plain = r.plain + extraPlain + subPlain;
      costCache += cost; costPlain += plain;
      readTotal += r.total + extraRead + subRead;
      rows.push({
        i: i + 1, t, prompt: r.total, read: r.matched, written: r.total - r.matched,
        warm: r.warm, cost, plain, extra, subCost, note,
        cumCost: costCache, cumPlain: costPlain, cumRead: readTotal,
      });
    });
    const last = rows[rows.length - 1];
    return {
      rows, readTotal, costCache, costPlain,
      finalContext: last ? last.prompt : 0,
      warmUntil: lastT + ttl, now: t, cachedAlive: useCache && cached && t - lastT <= ttl,
    };
  }

  // The 9-step trace from lesson 17.2. add = what the step puts into the context
  // (tool call + result), read off the differences of the table's second column.
  const TRACE = {
    system: 8000, task: 60,
    steps: [
      { name: 'запускает тесты — красные', add: 1560 },
      { name: 'читает файл с тестом', add: 1240 },
      { name: 'читает файл с кодом', add: 3040 },
      { name: 'исправляет код', add: 320 },
      { name: 'запускает тесты — снова красные', add: 1560 },
      { name: 'читает соседнюю функцию', add: 850 },
      { name: 'исправляет ещё раз', add: 270 },
      { name: 'запускает тесты — зелёные', add: 360 },
      { name: 'пишет финальный ответ', add: 300 }, // not in the table: nothing reads it
    ],
    reads: [8060, 9620, 10860, 13900, 14220, 15780, 16630, 16900, 17260],
  };

  const api = { PRICE, TTL_MIN, replyReads, chatReads, chatReadsClosed, splitSizes, chatsReads,
    commonPrefixTokens, simulate, TRACE };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CTX = api;
})(typeof window !== 'undefined' ? window : globalThis);
