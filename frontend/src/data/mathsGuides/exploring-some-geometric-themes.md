## Start with a shape that keeps repeating

Draw an equilateral triangle, mark the midpoints of its sides, join them, and remove the middle triangle. You are left with three smaller triangles. Do the same to each of those, and again, and again. The shape you are building is the Sierpinski triangle, and it is the entry point to this chapter: a figure made of smaller copies of itself, repeated without end.

The failure to name first is what happens to its measurements. As the copies get smaller, the perimeter keeps growing while the area keeps shrinking. A student who assumes "smaller copies, so less of everything" expects the perimeter to fall too, and it does the opposite. The Koch snowflake makes this sharper: its boundary grows without any limit while the area it encloses stays finite. Length and area do not behave the same way when a shape repeats itself.

## Fractals: the same shape at every scale

**Watch:** [The Sierpinski Triangle: A Fractal Built from a Geometric Sequence](https://www.youtube.com/watch?v=WRMzglUxmOk). It builds the triangle step by step; watch what happens to the number of copies at each step.

A fractal has self-similarity. Zoom into a part of it and you see the whole shape again, at a smaller size. That is not true of a circle, where zooming in shows something flatter and flatter, and it is not true of a triangle, where zooming in shows a straight edge.

Self-similarity is what lets you describe a fractal with a rule instead of a picture. The Sierpinski triangle is "take each triangle, remove its middle". The Koch curve is "replace each straight segment with a bump of four segments, each a third as long". The rule is short, the picture is complicated, and the repetition is what makes the two meet.

Counting is how you keep track. At each step, count the number of copies and the length of one copy. In the Koch curve each step replaces one segment with four, each a third as long, so the boundary is multiplied by 4/3 every step. After ten steps that is (4/3)¹⁰, roughly 18 times the original, and it keeps climbing. The enclosed area, by contrast, converges to a fixed number: the additions get smaller faster than the boundary grows.

## Visualising solids: faces, edges and vertices

**Watch:** [Polyhedra (V − E + F = 2)](https://www.youtube.com/watch?v=4rBkskqB_8s). It counts faces, edges and vertices on several solids and shows the relation holding each time.

A solid has three countable things: faces (flat surfaces), edges (where two faces meet) and vertices (corners). A cube has 6 faces, 12 edges and 8 vertices. A triangular prism has 5 faces, 9 edges and 6 vertices.

There is a relation that holds for every solid without holes in it: faces + vertices − edges = 2. For the cube, 6 + 8 − 12 = 2. For the triangular prism, 5 + 6 − 9 = 2. It is called Euler's formula, and it is the fastest check on a counting answer that exists in this chapter. If your counts give something other than 2, one of the three numbers is wrong, and you know it before the teacher does.

The failure here is counting faces as though a solid were a flat drawing. A cube drawn on paper shows three faces, but the solid has six, three of them hidden behind. Count what the solid has, not what the picture shows, and let Euler's formula tell you whether you were right.

## A worked example with a net

Take a triangular prism and unfold it into a net: two triangles and three rectangles. The two triangles are the ends, and the three rectangles wrap around the sides.

The wrong move is to call it a pyramid because it has triangles in it. A pyramid has one base and triangles meeting at a single apex; a prism has two identical ends and rectangular sides. The net settles the argument, because a prism's net always shows two congruent end faces, and a pyramid's never does.

Now count from the net. Faces: 2 triangles plus 3 rectangles is 5. Vertices: each triangle has 3, and no vertex is shared between the two ends, so 6. Edges: 3 around each triangle plus 3 along the sides, which is 9. Check: 5 + 6 − 9 = 2, so the counts are consistent.

## Drawing what you cannot see

The other half of visualising solids is the view. A solid seen from the front, the side and above gives three flat outlines, and those three outlines are enough to rebuild many simple shapes. A cylinder from the front is a rectangle, from above a circle. A cone from the front is a triangle, from above a circle with a point at its centre.

The failure is to assume a shape from one view. A front view that is a square could be a cube, a square prism, or a cylinder seen from the side. One view is never enough, which is why these questions always give you two or three.

## Six checks before you leave

1. A Sierpinski triangle is built by removing middle triangles. How many small triangles are left after three steps, starting from one?
2. Does the perimeter of the Koch curve grow or shrink at each step, and by what factor?
3. A cube has 6 faces and 8 vertices. How many edges does it have, and which formula gives you that?
4. A solid has 5 faces and 9 edges. How many vertices does it have?
5. Sketch the net of a triangular prism and count its faces.
6. A solid looks like a rectangle from the front and a circle from above. What is it?

**Answer check:** 1) Three steps triple the count each time: 3³ = 27. 2) It grows, by 4/3 at every step, because each segment becomes four segments of a third the length. 3) Twelve edges, from 6 + 8 − 12 = 2. 4) Six vertices, from 5 + v − 9 = 2. 5) Five faces: two triangles and three rectangles. 6) A cylinder. A rectangle in front and a circle above is what a cylinder looks like whether it stands or lies, which is exactly why one view is never enough.

## Hold the model, then practise

The model for this chapter is the rule that repeats. A fractal is a rule applied again and again, and a solid is a set of counts that must satisfy one relation. In both cases the arithmetic is short and the thinking is in the structure, so name the rule or the relation before you start counting.

[Open the Evater chapter chooser](/practice), then choose Mathematics and Exploring Some Geometric Themes. Evater is free to try.

## Source and scope

[NCERT Exploring Some Geometric Themes, Ganita Prakash Grade 8](https://ncert.nic.in/textbook/pdf/hegp204.pdf) supports the chapter identity and its two sections: fractals, and visualising solids. In the Part II book the chapter is numbered 4, and the PDF carries that numbering. Relevant chapter text was read. The examples, numbers and explanations here are original. This is a study guide, not an official NCERT answer key or a claim about exam weightage.

The cover image is the general geometry diagram from the blog set rather than one drawn for this chapter, because there is no fractal cover yet. It should be replaced with one drawn for this chapter.
