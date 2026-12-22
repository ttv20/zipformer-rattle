"""bench.py SECONDS SOUND.f32 NAME=COMMAND...: runs the commands in turns, and shows each one's fastest time.

A command prints "in N ms" to stderr for the sound. Turns and minimums make up for a busy computer."""
import re, shlex, subprocess, sys, time
seconds, sound, commands = float(sys.argv[1]), sys.argv[2], dict(a.split('=', 1) for a in sys.argv[3:])
times, end = {n: [] for n in commands}, time.time() + seconds
while time.time() < end:
    for name, command in commands.items():
        r = subprocess.run(shlex.split(command) + [sound], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        times[name].append(float(re.findall(r'in (\d+) ms', r.stderr)[-1]))
for name, t in times.items():
    t.sort()
    print(f'{name:12} min {t[0]:5.0f}  median {t[len(t)//2]:5.0f} ms  ({len(t)} runs)')
