# 方案C：四小图同机位并排（2x2 由拼版做，这里渲四张单图）
# PyMOL 一次会话渲四张：逐个 hide 其余三个
reinitialize
cd .
load 1oec.pdb, fgfr2
load 1agw.pdb, fgfr1
load 4k33.pdb, fgfr3
load 4qqj.pdb, fgfr4
remove resn HOH
align fgfr1 and polymer, fgfr2 and polymer
align fgfr3 and polymer, fgfr2 and polymer
align fgfr4 and polymer, fgfr2 and polymer
hide everything, all
bg_color white
select lig2, fgfr2 and resn AA2
select pocket2, byres(fgfr2 and polymer within 5.0 of lig2)
# 公共机位：先在四体全部显示的状态下 orient
show cartoon, fgfr1
show cartoon, fgfr2
show cartoon, fgfr3
show cartoon, fgfr4
orient lig2
turn x, -90
turn y, -12
zoom lig2, 12
# 关键：锁定视角后逐个 solo 渲染
# FGFR2
hide cartoon, fgfr1 or fgfr3 or fgfr4
show cartoon, fgfr2; color 0x7B4FA8, fgfr2
show sticks, pocket2
util.cbaw pocket2
color 0x5B2C87, pocket2 and name C
set ray_trace_mode, 0
set antialias, 2
set ray_shadows, 0
set ambient, 0.42
set direct, 0.62
set ray_opaque_background, off
ray 1400, 1400
png ../assets/optC_fgfr2.png
# FGFR1
hide cartoon, fgfr2
hide sticks, pocket2
show cartoon, fgfr1; color 0x4A7EBB, fgfr1
ray 1400, 1400
png ../assets/optC_fgfr1.png
hide cartoon, fgfr1
show cartoon, fgfr3; color 0x37A05A, fgfr3
ray 1400, 1400
png ../assets/optC_fgfr3.png
hide cartoon, fgfr3
show cartoon, fgfr4; color 0xC97B29, fgfr4
ray 1400, 1400
png ../assets/optC_fgfr4.png
quit
