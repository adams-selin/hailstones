# hailstones

Notebook to create 3D hailstone surface triangular mesh and output as an STL file.
Includes code to add equidistant lobes to the hailstone, of custom length and width.
Also code to print the lobey hailstone as two halves that screw together, with an
instrument hole in the middle.

Method to calculate equidistant points on a sphere was from Deserno 2004: <https://www.cmu.edu/biolphys/deserno/pdf/sphere_equi.pdf>.

To just create a 3D mesh, use: render_oblate_hailstone_lobes.ipynb. You can create a spherical hailstone by setting the radii equal to each other.

To create a 3D mesh of two oblate hailstone halves that screw together, use: oblate_lobes_threaded_halves.ipynb.
