import http from 'node:http';
import { readFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';

const home = dirname(fileURLToPath(import.meta.url));
const port = Number(process.env.PORT || 4187);
const origin = process.env.PUBLIC_ORIGIN || 'http://127.0.0.1:' + port;
const host = process.env.HOST || '127.0.0.1';
if (host !== '127.0.0.1' && !origin.startsWith('https://')) throw Error('Set PUBLIC_ORIGIN to your public HTTPS origin');
if (new URL(origin).origin !== origin) throw Error('PUBLIC_ORIGIN must be an origin without a trailing slash');
process.umask(0o077);
const data = resolve(process.env.ROGUE_DATA || resolve(home, '.data'));
mkdirSync(data, {recursive:true, mode:0o700});
const db = new DatabaseSync(resolve(data, 'pilot.sqlite'));
db.exec(`
  CREATE TABLE IF NOT EXISTS leads(email TEXT PRIMARY KEY COLLATE NOCASE, source TEXT, interest TEXT, created INTEGER);
  CREATE TABLE IF NOT EXISTS traffic(source TEXT PRIMARY KEY, views INTEGER);
`);
const purge = () => db.exec("DELETE FROM leads WHERE created <= unixepoch('now','-90 days')");
purge();
if (process.argv[2] === 'stats') {
  console.table(db.prepare(`SELECT t.source, views, count(email) AS requests,
    sum(CASE WHEN interest='custom' THEN 1 ELSE 0 END) AS custom,
    sum(CASE WHEN interest='api' THEN 1 ELSE 0 END) AS api,
    sum(CASE WHEN interest='volume' THEN 1 ELSE 0 END) AS volume
    FROM traffic t LEFT JOIN leads l ON l.source=t.source GROUP BY t.source`).all());
  db.close();
  process.exit(0);
}
setInterval(purge, 60000).unref();
const sources = new Set(['direct','github','hf','hn','reddit','local','ollama','x','sillytavern','producthunt']);
const channel = value => sources.has(value) ? value : value ? 'other' : 'direct';
const files = new Map(Object.entries({
  '/':'text/html', '/style.css':'text/css', '/app.js':'text/javascript', '/results.js':'text/javascript'
}).map(([path,type]) => [path, [type,readFileSync(resolve(home,'site',path === '/' ? 'index.html' : path.slice(1)))]]));
const view = db.prepare('INSERT INTO traffic VALUES(?,1) ON CONFLICT(source) DO UPDATE SET views=views+1');
const join = db.prepare('INSERT OR IGNORE INTO leads VALUES(?,?,?,unixepoch())');
const server = http.createServer(async (req,res) => {
  function send(status, body='', type='text/plain') {
    res.writeHead(status, {'Content-Type':type+'; charset=utf-8','Cache-Control':'no-store',
      'Content-Security-Policy':"default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
      'Referrer-Policy':'no-referrer','X-Content-Type-Options':'nosniff'});
    res.end(body);
  }
  try {
    const url = new URL(req.url,origin);
    if (files.has(url.pathname) && ['GET','HEAD'].includes(req.method)) {
      if (url.pathname === '/' && req.method === 'GET') view.run(channel(url.searchParams.get('utm_source')));
      const [type, body] = files.get(url.pathname);
      return send(200,body,type);
    }
    if (url.pathname !== '/join' || req.method !== 'POST') return send(404);
    if (req.headers.origin !== origin || req.headers['content-type'] !== 'application/json') return send(403);
    if (!(Number(req.headers['content-length']) <= 2048)) return send(413);
    let raw = '';
    req.setEncoding('utf8');
    for await (const chunk of req) raw += chunk;
    const input = JSON.parse(raw);
    const email = typeof input?.email === 'string' ? input.email.trim() : '';
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || email.length > 254 ||
        !['api','custom','volume'].includes(input.interest) || input.consent !== true) return send(400);
    join.run(email,channel(input.source),input.interest);
    return send(204);
  } catch (error) {
    return send(error instanceof SyntaxError ? 400 : 503);
  }
});
server.requestTimeout = 10000;
server.listen(port,host,() => console.log('Rogue pilot at '+origin));
