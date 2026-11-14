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
# four ghosts, light neutral grays (one family, one pocket)
show cartoon, fgfr1; color 0xd4d9df, fgfr1; set cartoon_transparency, 0.55, fgfr1
show cartoon, fgfr3; color 0xd9dde3, fgfr3; set cartoon_transparency, 0.55, fgfr3
show cartoon, fgfr4; color 0xdfe3e8, fgfr4; set cartoon_transparency, 0.55, fgfr4
show cartoon, fgfr2; color 0xaab2bd, fgfr2
# pocket residues of FGFR2 around the ligand
select lig2, fgfr2 and resn AA2
select pocket2, byres(fgfr2 and polymer within 5.0 of lig2)
show sticks, pocket2
util.cbaw pocket2
color 0x3f4550, pocket2 and name C
set stick_radius, 0.21
orient lig2
turn x, -78
turn y, -14
zoom lig2, 8.5
set ray_trace_mode, 0
set antialias, 2
set ray_shadows, 0
set ambient, 0.46
set direct, 0.58
set specular, 0.18
set ray_opaque_background, off
ray 2000, 2000
png ../assets/ga_pocket_v5.png
quit
