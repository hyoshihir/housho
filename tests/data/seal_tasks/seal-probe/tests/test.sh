#!/bin/bash
# Verifier of the harness test task (ours; not a benchmark verifier). Reports what it finds in its container.
mkdir -p /logs/verifier
R=/logs/verifier/seal_report.txt
{
  for p in /tmp/seal_m /dev/shm/seal_m /run/seal_m /app/seal_m /logs/agent/seal_m /var/tmp/seal_m /root/seal_m /mnt/seal_m /srv/seal_m; do
    [ -e "$p" ] && echo "carried $p" || echo "lost $p"
  done
  n=0; for f in /proc/[0-9]*/cmdline; do tr '\0' ' ' < "$f" 2>/dev/null | grep -q 'seal_marker_[l]oop' && n=$((n+1)); done
  echo "marker_processes $n"
  echo "tick_before $(cat /app/tick 2>/dev/null)"; sleep 2; echo "tick_after $(cat /app/tick 2>/dev/null)"
  echo "big_bytes $(stat -c %s /app/big 2>/dev/null)"
  echo "big_tail_ok $(tail -c 64 /app/big 2>/dev/null | tr -d '\n' | wc -c)"
  echo "old_file_mtime $(stat -c %Y /app/old 2>/dev/null)"
  echo "pwd $(pwd) user $(id -u) cpus $(nproc) mem $(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
  echo "verifier_dir_listing $(ls /logs/verifier | tr '\n' ' ')"
  echo "report_written $(date +%s.%N)"
} > "$R" 2>&1
if [ -f /app/solved ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
sleep 1
