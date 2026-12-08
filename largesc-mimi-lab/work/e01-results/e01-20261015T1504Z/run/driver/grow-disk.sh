#!/usr/bin/env bash
# Ampliación en caliente del disco raíz tras modify-volume a 300 GB (sin parar la VM ni el run).
set -u
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT
df -Th /
SRC=$(findmnt -n -o SOURCE /); FS=$(findmnt -n -o FSTYPE /); echo "src=$SRC fs=$FS"
DEV=$(lsblk -no PKNAME "$SRC" 2>/dev/null | head -1); PART=$(echo "$SRC" | grep -o '[0-9]*$')
echo "disco=/dev/$DEV particion=$PART"
command -v growpart >/dev/null || { echo "falta growpart"; exit 3; }
growpart "/dev/$DEV" "$PART"; echo "growpart rc=$?"
case "$FS" in ext4) resize2fs "$SRC" ;; xfs) xfs_growfs / ;; *) echo "fs no previsto: $FS"; exit 4 ;; esac
echo "resize rc=$?"
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT; df -Th /
