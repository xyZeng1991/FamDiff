reinitialize
cd pymol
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
show cartoon, fgfr1; color 0xc4d2e6, fgfr1; set cartoon_transparency, 0.85, fgfr1
show cartoon, fgfr3; color 0xc5d8cd, fgfr3; set cartoon_transparency, 0.85, fgfr3
show cartoon, fgfr4; color 0xeed9c3, fgfr4; set cartoon_transparency, 0.85, fgfr4
show cartoon, fgfr2; color 0x7b4fa8, fgfr2
select lig2, fgfr2 and resn AA2
select pocket2, byres(fgfr2 and polymer within 5.0 of lig2)
select cys491, fgfr2 and resi 491
select asn549, fgfr2 and resi 549
select ala567, fgfr2 and resi 567
# cavity surface: uniform grey, independent of atom colors, cut open near C491-SG
# sticks: element coloring, purple carbons, thicker
show sticks, pocket2
util.cbaw pocket2
color 0x5b2c87, pocket2 and name C
set stick_radius, 0.20
# key residues
color 0xd95f02, cys491 and name C
color 0x1f9ec9, asn549 and name C
color 0x2e9e77, ala567 and name C
show spheres, cys491 and name SG
set sphere_scale, 0.95, cys491 and name SG
color 0xd95f02, cys491 and name SG
set sphere_quality, 4
# kill black backfaces
set backface_cull, 0
set two_sided_lighting, 1
# camera as v3
orient lig2
turn x, -90
turn y, -12
zoom pocket2, 11
set ray_trace_mode, 0
set antialias, 2
set ray_shadows, 0
set ambient, 0.42
set direct, 0.62
set specular, 0.2
set ray_opaque_background, off
ray 1600, 1240
png ../assets/panel_a_v9.png
quit
