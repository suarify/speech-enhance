# Deployment

Production host: `76.13.214.174` (srv1807858), Debian 13, Caddy on 80/443.

## Paths

| Path | What |
| --- | --- |
| `/opt/voicefixer` | git checkout, deployed via read-only deploy key |
| `/opt/voicefixer/dist` | static site served by Caddy (249 MB with weights) |
| `/opt/voicefixer/deploy.sh` | `git pull` + rebuild |

## Update the site

```sh
ssh root@76.13.214.174
/opt/voicefixer/deploy.sh
```

`deploy.sh` runs `git pull --ff-only`, then `node scripts/build-static.mjs --with-weights`.

## Caddy

The site blocks live in `deploy/caddy/`. To enable one, append it to
`/etc/caddy/Caddyfile`, validate, then reload:

```sh
cat deploy/caddy/speech-enhance.caddyfile >> /etc/caddy/Caddyfile
caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
systemctl reload caddy
```

Caddy issues the certificate automatically once the DNS A record exists.
The block never gets a certificate while the record is missing, and the failed
validations count against the Let's Encrypt rate limit, so add DNS first.

## Cloud mode API

`server/py/server.py <port> --api-only` runs the enhancement API on its own.
Caddy proxies `/api/*` to it.

The service is started detached (the ssh-mcp policy denies writes to
`/etc/systemd`, so the unit in `deploy/systemd/` has to be installed by hand):

```sh
cp deploy/systemd/speechenhance-api.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now speechenhance-api
```

Without systemd access, run it detached:

```sh
cd /opt/voicefixer
setsid nohup .venv/bin/python server/py/server.py 8199 --api-only > /var/log/speechenhance-api.log 2>&1 < /dev/null &
```

Check it: `curl https://speech-enhance.suarify.my/api/health`

## Crawler files

`public/robots.txt`, `public/sitemap.xml` and `public/llms.txt` are copied to
the `dist/` root by the build, so they answer at the domain root next to the
app.

## DNS

| Name | Type | Value |
| --- | --- | --- |
| `speech-enhance.suarify.my` | A | `76.13.214.174` |
| `audio-enhance.suarify.my` | A | `76.13.214.174` |

Both names serve the same build. Keep one canonical name per release note and
make the other a `redir` if you want a single public URL.

## Why WebGPU matters

The browser client needs a secure context (https or localhost) for WebGPU,
AudioWorklet and microphone access. `file://` will not work.
