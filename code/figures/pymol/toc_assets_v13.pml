reinitialize
cd .
load 1oec.pdb, fgfr2
load 1agw.pdb, fgfr1
load 4k33.pdb, fgfr3
load 4xcu.pdb, fgfr4
remove resn HOH
align fgfr1 and polymer, fgfr2 and polymer
align fgfr3 and polymer, fgfr2 and polymer
align fgfr4 and polymer, fgfr2 and polymer
hide everything, all
bg_color white

# 统一视角
select lig2, fgfr2 and resn AA2
orient lig2
turn x, -78
turn y, -14
zoom lig2, 9.0

set ray_trace_mode, 0
set antialias, 2
set ray_shadows, 0
set ambient, 0.46
set direct, 0.58
set specular, 0.18
set ray_opaque_background, off
set stick_radius, 0.21
set two_sided_lighting, 1
set transparency, 0.72

# ---- v13 素材 1：四受体各染亚型色（与徽章/曲线色闭环），配体统一深青 ----
python
TINT = {"fgfr1": "0xB8A9C9", "fgfr2": "0x88B799", "fgfr3": "0x95A8B8", "fgfr4": "0xDDA38E"}
LIG = {"fgfr1": "SU2", "fgfr2": "AA2", "fgfr3": "ACP", "fgfr4": "40M"}
def render_one(rec, lig_resn, out):
    cmd.hide("everything", "all")
    cmd.show("cartoon", rec)
    cmd.color(TINT[rec], rec)
    lig = f"{rec} and resn {lig_resn}"
    cmd.select("ligx", lig)
    cmd.select("pkx", f"byres({rec} and polymer within 5.0 of {lig})")
    cmd.show("lines", "pkx")
    cmd.color("0xb9bec7", "pkx")
    cmd.show("sticks", "ligx")
    cmd.util.cbaw("ligx")
    cmd.color("0x2f6f8f", "ligx and name C")
    cmd.ray(1100, 1100)
    cmd.png(out, dpi=300)
    print("RENDERED", out)
for r in ("fgfr1", "fgfr2", "fgfr3", "fgfr4"):
    render_one(r, LIG[r], f"../assets/toc13_{r}.png")
python end

# ---- v13 素材 2：生成分子 sticks + 半透明分子面（mesh 证据感） ----
delete all
load ../../../data/b1/normal/pocket_000/mols.sdf, gen
# 取第一个分子（与 GA 用过的池一致）
split_states gen, 1, 1
delete gen
select m0, "(all)"
show sticks, m0
util.cbaw m0
color 0x5B2C87, m0 and name C
set stick_radius, 0.28
show surface, m0
set transparency, 0.78, m0
set surface_color, 0x9B7EDE
set surface_quality, 1
set ray_opaque_background, off
orient m0
zoom m0, 6.5, complete=1
ray 900, 900
png ../assets/toc13_mol_mesh.png, dpi=300
print("RENDERED molecule mesh")
quit
