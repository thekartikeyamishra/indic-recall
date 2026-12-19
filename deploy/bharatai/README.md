# Scheme finder for thebharatai.me

A search-only site for `search.thebharatai.me`. It runs on a CPU and used about 550 MB of memory in
testing, so choose a server with at least 1 GB.

## Try it on Windows first

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[e5]"
python scripts/get_e5.py
$env:INDICRECALL_EMBEDDER = "e5"
$env:INDICRECALL_DB = "data/schemes.db"
$env:INDICRECALL_PUBLIC = "1"
$env:INDICRECALL_GROUP_BY = "scheme"
$env:INDICRECALL_MIN_SIMILARITY = "0.80"
$env:INDICRECALL_SITE = "deploy/bharatai/site.json"
indicrecall add deploy/bharatai/schemes.jsonl --sync
indicrecall serve
```

Open http://127.0.0.1:8080. These settings last until you close the terminal.

## Put it online

**Your own server**, with Docker installed:

1. Where you manage DNS, add an `A` record: name `search`, value the server's IP address.
2. Open ports 80 and 443.
3. Run `docker compose -f deploy/bharatai/compose.yaml up -d --build`

Caddy obtains the HTTPS certificate by itself.

**A container host** that builds from a Dockerfile: point it at `deploy/bharatai/Dockerfile` with the
project root as context. The app listens on `PORT`. Set `INDICRECALL_HOSTS` to your host names, and
`INDICRECALL_PROXIES` to the number of proxies the host puts in front, usually 1. Get this right:
with 0, all visitors share one rate limit; too high, and visitors can dodge it.

Vercel serves the main site but is not suited to this app, which keeps its index and model in memory.

## Link to it

A link can carry a search: `https://search.thebharatai.me/#q=beti%20ke%20liye%20bachat%20khata`

## Update the schemes

```powershell
node scripts/export_schemes.js C:\path\to\thebharataime
python scripts/check_queries.py deploy/bharatai/schemes.jsonl deploy/bharatai/queries.jsonl
```

Then build again. New schemes need a short description in `overrides.json`.

## Quality

With the settings above, on 50 queries in six styles (English, Hindi, Marathi, Telugu, Tamil and
romanised): the right scheme came first for 40 of 42 and in the top three for all 42. Of 8 off-topic
queries, 7 returned nothing. The queries and the descriptions were written by the same author and the
settings were tuned on them, so real visitors will do less well. Collect real queries, with consent,
before quoting a number.

## Left out on purpose

- **Stand-Up India.** It ended on 31 March 2025.
- **UP Free Laptop.** Its eligibility and amount could not be confirmed.
- **Amounts and eligibility rules.** They change. Results link to the official site instead.

The Hindi and English descriptions should be read by a fluent speaker before launch.
