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

# 统一视角：以 FGFR2 配体定机位（四受体已对齐到同一参考系）
select lig2, fgfr2 and resn AA2
orient lig2
turn x, -78
turn y, -14
zoom lig2, 9.0

# 渲染参数（沿用 Fig1a/ga_pocket_v5 的已验收光照）
set ray_trace_mode, 0
set antialias, 2
set ray_shadows, 0
set ambient, 0.46
set direct, 0.58
set specular, 0.18
set ray_opaque_background, off
set stick_radius, 0.21
set two_sided_lighting, 1

# ---- 宏：单受体一格（统一浅灰卡通 + 自身配体 + 口袋残基，刻意同质化）----
# 用法：先 enable 目标受体再 ray
python
def render_one(rec, lig_resn, out):
    cmd.hide("everything", "all")
    cmd.show("cartoon", rec)
    cmd.color("0xb7bdc7", rec)
    cmd.set("cartoon_transparency", "0.0", rec)
    lig = f"{rec} and resn {lig_resn}"
    pocket = f"byres({rec} and polymer within 5.0 of {lig})"
    cmd.select("ligx", lig)
    cmd.select("pkx", pocket)
    cmd.show("sticks", "pkx")
    cmd.color("0x3f4550", "pkx and name C")
    cmd.show("sticks", "ligx")
    cmd.util.cbaw("ligx")
    cmd.color("0x2f6f8f", "ligx and name C")
    cmd.ray(1100, 1100)
    cmd.png(out, dpi=300)
    print("RENDERED", out)
render_one("fgfr1", "SU2", "../assets/toc_pk_fgfr1.png")
render_one("fgfr2", "AA2", "../assets/toc_pk_fgfr2.png")
render_one("fgfr3", "ACP", "../assets/toc_pk_fgfr3.png")
render_one("fgfr4", "40M", "../assets/toc_pk_fgfr4.png")
python end
quit
