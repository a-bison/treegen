import argparse
from copy import deepcopy
import dataclasses
import cmath
import math
import typing as t

from PIL import Image
from PIL import ImageDraw


@dataclasses.dataclass
class Point:
    x: float
    y: float

    def to_tuple(self) -> tuple[float, float]:
        return self.x, self.y

    def to_int_tuple(self) -> tuple[int, int]:
        return int(self.x), int(self.y)

    def __add__(self, other: 'Point') -> 'Point':
        return Point(self.x + other.x, self.y + other.y)

    def __sub__(self, other: 'Point') -> 'Point':
        return Point(self.x - other.x, self.y - other.y)

    def __mul__(self, other: t.Union['Point', float]) -> 'Point':
        if isinstance(other, Point):
            return Point(self.x * other.x, self.y * other.y)
        else:
            return Point(self.x * other, self.y * other)

    def __rmul__(self, other: t.Union['Point', float]) -> 'Point':
        return self * other

    def __pow__(self, other: t.Union['Point', float]) -> 'Point':
        if isinstance(other, Point):
            return Point(self.x ** other.x, self.y ** other.y)
        else:
            return Point(self.x ** other, self.y ** other)

    def __truediv__(self, other: t.Union['Point', float]) -> 'Point':
        if isinstance(other, Point):
            return Point(self.x / other.x, self.y / other.y)
        else:
            return Point(self.x / other, self.y / other)

    def rotate(self, angle: float) -> 'Point':
        # Note: we invert Y before and after rotation since we're
        # using image coordinates
        z = complex(self.x, -self.y) * cmath.rect(1, angle)
        return Point(z.real, -z.imag)


@dataclasses.dataclass
class Rect:
    # Since these rects are only being used to draw the tree, base is the coordinate of the
    # bottom center of the rectangle.
    base: Point
    size: Point
    angle: float
    tag: str

    def tip(self) -> Point:
        return Point(0, -self.size.y).rotate(self.angle) + self.base

    def calc_polygon(self) -> list[Point]:
        poly = [
            Point(-self.size.x/2, 0),
            Point( self.size.x/2, 0),
            self.size * Point(1/2, -1),
            self.size * Point(-1/2, -1)
        ]

        for i, pt in enumerate(poly):
            poly[i] = pt.rotate(self.angle) + self.base

        return poly


# Find a bounding box containing every listed polygon
def find_bounding_box(polygons: list[list[Point]]) -> tuple[Point, Point]:
    bounds = (Point(0, 0), Point(0, 0))

    for polygon in polygons:
        for pt in polygon:
            if pt.x < bounds[0].x:
                bounds[0].x = pt.x
            if pt.x > bounds[1].x:
                bounds[1].x = pt.x
            if pt.y < bounds[0].y:
                bounds[0].y = pt.y
            if pt.y > bounds[1].y:
                bounds[1].y = pt.y

    return bounds


class DrawItem:
    def __init__(self, rect: Rect):
        self.source_rect = rect
        self.polygon = rect.calc_polygon()

    def update_polygon(self) -> None:
        self.polygon = self.source_rect.calc_polygon()

    def polygon_as_tuples(self) -> list[tuple[float, float]]:
        return [pt.to_tuple() for pt in self.polygon]

    def draw_polygon(self, draw_context: ImageDraw.Draw, color: tuple[int, int, int, int]) -> None:
        draw_context.polygon(self.polygon_as_tuples(), color, (0, 0, 0, 255), 0)

    def paste_img(self, dest: Image.Image, src: Image.Image) -> None:
        scaled = src.resize(self.source_rect.size.to_int_tuple())

        # Rotation is annoying here, since image expansion only works
        # properly if we use the center of the image as the pivot. So, need
        # to do some geometry to figure out where to paste the resulting image.
        rotated = scaled.rotate(math.degrees(self.source_rect.angle), expand=True)
        rotated_center = Point(rotated.width, rotated.height) / 2.0

        # Location of base within `rotated`
        local_base_offset = Point(0, self.source_rect.size.y/2).rotate(self.source_rect.angle) + rotated_center

        dest.paste(rotated, (self.source_rect.base - local_base_offset).to_int_tuple(), rotated)


class DrawData:
    def __init__(self, rects: list[Rect]):
        self.items = [DrawItem(deepcopy(rect)) for rect in rects]

        # Find bounding box of all rects in the tree to work out
        # how big the image should be.
        bounding_box = find_bounding_box([item.polygon for item in self.items])

        # Shift everything so all coordinates are positive and fit
        # inside the image.
        for item in self.items:
            item.source_rect.base -= bounding_box[0]
            item.update_polygon()

        self.size = bounding_box[1] - bounding_box[0]

    # Creates a new image of the appropriate size to draw the tree
    def create_blank_image(self, background: bool = True) -> Image.Image:
        return Image.new(
            "RGBA",
            self.size.to_int_tuple(),
            (255, 255, 255, 255 if background else 0)
        )

    def draw(
        self,
        background: bool = True,
        branch_image: Image.Image | None = None,
        leaf_image: Image.Image | None = None
    ) -> Image.Image:
        out_image = self.create_blank_image(background)

        draw_context = ImageDraw.Draw(out_image)

        tag_map = {
            "branch": (branch_image, (150, 75, 0, 255)),
            "leaf": (leaf_image, (115, 184, 57, 255))
        }

        for item in self.items:
            style_img, style_color = tag_map[item.source_rect.tag]
            if style_img:
                item.paste_img(out_image, style_img)
            else:
                item.draw_polygon(draw_context, style_color)

        return out_image


@dataclasses.dataclass
class TreeConfig:
    growth: Point
    trunk_size: Point
    leaf_size: Point | None
    spread: float
    branches: int
    levels: int


def __generate_tree(
    output: list[Rect],
    config: TreeConfig,
    base_rect: Rect,
    level: int
) -> None:
    output.append(deepcopy(base_rect))

    if level == config.levels:
        if config.leaf_size is not None:
            output[-1].size = config.leaf_size * (config.growth ** (level - 1))

        output[-1].tag = "leaf"
        return

    angle_inc = config.spread / (config.branches - 1)

    new_rect = Rect(
        base_rect.tip(),
        base_rect.size * config.growth,
        base_rect.angle - config.spread/2,
        "branch"
    )

    for _ in range(config.branches):
        __generate_tree(output, config, new_rect, level + 1)
        new_rect.angle += angle_inc


def generate_tree(config: TreeConfig) -> list[Rect]:
    trunk_rect = Rect(
        Point(0, 0),
        config.trunk_size,
        0,
        "branch"
    )

    out = []
    __generate_tree(out, config, trunk_rect, 1)
    return out


def parse_point(s: str) -> Point:
    x, y = s.split(",")
    return Point(float(x.strip()), float(y.strip()))


def prepare_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generates tree images.")

    parser.add_argument(
        "--growthH",
        help="How much each element's height should grow/shrink with each level",
        type=float,
        default=0.7
    )
    parser.add_argument(
        "--growthW",
        help="How much each element's width should grow/shrink with each level",
        type=float,
        default=0.5
    )
    parser.add_argument(
        "--trunkH",
        help="The height of the trunk.",
        type=float,
        default=300.0
    )
    parser.add_argument(
        "--trunkW",
        help="The width of the trunk.",
        type=float,
        default=50.0
    )
    parser.add_argument(
        "--leaf-size",
        help="Optional. Format is \"WIDTH,HEIGHT\". If specified, overrides the size of the leaves. Will be scaled appropriately.",
        dest="leaf_size",
        type=str,
        default=None
    )
    parser.add_argument(
        "--branches",
        help="Number of branches each level should have.",
        type=int,
        default=5
    )
    parser.add_argument(
        "--levels",
        help="Number of levels the tree should have.",
        type=int,
        default=4
    )
    parser.add_argument(
        "--spread",
        help="Angle branches should spread over, in degrees.",
        type=float,
        default=140
    )
    parser.add_argument(
        "--branch-image",
        help="The filename of an image to use for branches (instead simple filled rectangles)",
        dest="branch_image",
        type=str,
        default=None
    )
    parser.add_argument(
        "--leaf-image",
        help=(
            "The filename of an image to use for leaves (instead of simple filled rectangles). If "
            "--branch-image is specified and this option is not, then the leaves will use the branch image."
        ),
        dest="leaf_image",
        type=str,
        default=None
    )
    parser.add_argument(
        "--no-background",
        help="If specified, removes the background from the output image.",
        dest="no_background",
        action="store_true"
    )
    parser.add_argument(
        "--output", "-o",
        help="The name of the file to output. Defaults to \"tree.png\".",
        type=str,
        default="tree.png"
    )

    return parser


def main():
    parser = prepare_argparser()
    args = parser.parse_args()

    leaf_size: None | Point = None
    if args.leaf_size:
        leaf_size = parse_point(args.leaf_size)

    tree_config = TreeConfig(
        growth=Point(args.growthW, args.growthH),
        trunk_size=Point(args.trunkW, args.trunkH),
        leaf_size=leaf_size,
        spread=math.radians(args.spread),
        branches=args.branches,
        levels=args.levels
    )

    outfile = args.output

    tree_rects = generate_tree(tree_config)
    draw_data = DrawData(tree_rects)

    branch_image = None
    if args.branch_image:
        branch_image = Image.open(args.branch_image).convert("RGBA")

    if args.leaf_image:
        leaf_image = Image.open(args.leaf_image).convert("RGBA")
    else:
        leaf_image = branch_image

    img = draw_data.draw(
        background=not args.no_background,
        branch_image=branch_image,
        leaf_image=leaf_image
    )

    img.save(outfile)
    print(f"Wrote output to \"{outfile}\".")


if __name__ == "__main__":
    main()
