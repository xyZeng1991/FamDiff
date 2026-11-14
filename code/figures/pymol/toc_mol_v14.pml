reinitialize
cd .
python
SDF = "../../../data/b1/normal/pocket_000/mols.sdf"
cmd.load(SDF, "gen")
cmd.create("m1", "gen", 1, 1)
cmd.delete("gen")
cmd.hide("everything", "all")
cmd.show("sticks", "m1")
cmd.util.cbaw("m1")
cmd.color("0x5B2C87", "m1 and name C")
cmd.set("stick_radius", "0.28")
cmd.show("surface", "m1")
cmd.set("transparency", "0.78", "m1")
cmd.set("surface_color", "0x9B7EDE")
cmd.set("surface_quality", "1")
cmd.set("ray_opaque_background", "off")
cmd.set("ray_trace_mode", "0")
cmd.set("antialias", "2")
cmd.set("ray_shadows", "0")
cmd.set("ambient", "0.46"); cmd.set("direct", "0.58"); cmd.set("specular", "0.18")
cmd.orient("m1")
cmd.zoom("m1", 8.5, complete=1)
cmd.ray(900, 900)
cmd.png("../assets/toc14_mol.png", dpi=300)
print("RENDERED toc14_mol")
python end
