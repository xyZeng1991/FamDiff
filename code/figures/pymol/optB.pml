# 方案B：四体叠合拉远（zoom 20，整体形貌）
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
show cartoon, fgfr1; color 0x4A7EBB, fgfr1; set cartoon_transparency, 0.50, fgfr1
show cartoon, fgfr3; color 0x37A05A, fgfr3; set cartoon_transparency, 0.50, fgfr3
show cartoon, fgfr4; color 0xC97B29, fgfr4; set cartoon_transparency, 0.50, fgfr4
show cartoon, fgfr2; color 0x7B4FA8, fgfr2
select lig2, fgfr2 and resn AA2
select pocket2, byres(fgfr2 and polymer within 5.0 of lig2)
show sticks, pocket2
util.cbaw pocket2
color 0x5B2C87, pocket2 and name C
set stick_radius, 0.22
select cys491, fgfr2 and resi 491
select asn549, fgfr2 and resi 549
select ala567, fgfr2 and resi 567
color 0xD95F02, cys491 and name C
color 0x1F9EC9, asn549 and name C
color 0x2E9E77, ala567 and name C
show spheres, cys491 and name SG
set sphere_scale, 1.1, cys491 and name SG
color 0xD95F02, cys491 and name SG
set backface_cull, 0
set two_sided_lighting, 1
orient lig2
turn x, -90
turn y, -12
zoom lig2, 24
set ray_trace_mode, 0
set antialias, 2
set ray_shadows, 0
set ambient, 0.42
set direct, 0.62
set specular, 0.2
set ray_opaque_background, off
ray 2200, 2200
png ../assets/optB.png
quit
