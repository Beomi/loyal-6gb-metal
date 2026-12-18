#!/usr/bin/env python3
"""Render the existing service layout for a fresh Mac without loading a job."""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import plistlib
import shutil
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABEL = 'com.local.loyal-6gb'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tailscale-ip', required=True, type=ipaddress.IPv4Address)
    parser.add_argument('--port', type=int, default=18080, choices=(18080, 28080))
    parser.add_argument('--output', required=True, type=Path,
                        help='New staging directory. Runtime paths use ~/.local/share/loyal-6gb.')
    opts = parser.parse_args()
    if opts.tailscale_ip not in ipaddress.ip_network('100.64.0.0/10'):
        parser.error('Supply this Mac’s Tailscale IPv4 address.')
    os.umask(0o077)
    prefix = Path.home()/'.local/share/loyal-6gb'
    dst = opts.output.expanduser().resolve()
    if dst.exists():
        parser.error('Use a new directory. Existing configurations are left in place.')

    def render(name):
        return (HERE/name).read_text().replace('@PORT@', str(opts.port)).replace(
            '@TAIL_IP@', str(opts.tailscale_ip))

    plist = render(LABEL+'.plist.in').replace('@ROOT@', escape(str(prefix)))
    cfg = plistlib.loads(plist.encode())
    assert cfg['Label'] == LABEL
    catalog = json.dumps(str(prefix/'cli/loyal-model.json'), ensure_ascii=False)
    toml = render('codex.toml.in').replace('@CATALOG_JSON@', catalog)
    for path in ('bin', 'model', 'logs', 'experimental', 'cli/claude', 'cli/codex'):
        (dst/path).mkdir(parents=True, exist_ok=True)
    (dst/(LABEL+'.plist')).write_text(plist)
    (dst/'status.sh').write_text(render('status.sh.in'))
    (dst/'status.sh').chmod(0o700)
    shutil.copyfile(ROOT/'bin/start-loyal', dst/'bin/start-loyal')
    (dst/'bin/start-loyal').chmod(0o700)
    (dst/'cli/codex/config.toml').write_text(toml)
    for f in ('loyal-model.json', 'aliases.zsh'):
        shutil.copyfile(ROOT/'cli'/f, dst/'cli'/f)
    bridge = (ROOT/'cli/loyal-cli.py').read_text()
    (dst/'cli/loyal-cli.py').write_text(bridge.replace('18080', str(opts.port)))
    print('Staged files in', dst)
    print('Install directory for this account:', prefix)


if __name__ == '__main__':
    main()
