"""Shared height/width options for VisDrone and UAV evaluation."""


def crop_dimensions(crop_size=640, crop_height=None, crop_width=None):
    """Return a validated H,W pair, accepting legacy square sizes."""
    if isinstance(crop_size, int):
        height, width = crop_size, crop_size
    else:
        if len(crop_size) != 2:
            raise ValueError("Crop dimensions must be a HEIGHT, WIDTH pair.")
        height, width = crop_size
    height = height if crop_height is None else crop_height
    width = width if crop_width is None else crop_width
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
           for value in (height, width)):
        raise ValueError("Crop height and width must be positive integers.")
    return height, width


def add_inference_dimension_arguments(parser):
    overlap = parser.add_mutually_exclusive_group()
    overlap.add_argument("--overlap", type=float, help="Overlap fraction; default config overlap or 0.20")
    overlap.add_argument("--overlap-percent", type=float, help="Overlap percentage, e.g. 20")
    parser.add_argument("--config", help="YAML containing input_height, input_width and overlap")
    parser.add_argument("--crop-height", "--input-height", "--height", type=int, help="Crop/model input height in pixels; default config height or 640")
    parser.add_argument("--crop-width", "--input-width", "--width", type=int, help="Crop/model input width in pixels; default config width or 640")
    parser.add_argument("--crop-size", type=int, help="Legacy square size; do not combine with height/width flags")
    parser.add_argument("--imgsz", type=int, nargs="+", help="Standard inference SIZE or HEIGHT WIDTH; default crop dimensions")


def resolve_inference_dimensions(args):
    """CLI overrides config dimensions; legacy --crop-size still means a square."""
    config = {}
    if args.config:
        import yaml
        with open(args.config, encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict):
            raise ValueError("--config must contain a YAML mapping.")
        if "input_height" not in config or "input_width" not in config:
            raise ValueError("--config must define input_height and input_width.")
    if args.crop_size is not None and (args.crop_height is not None or args.crop_width is not None):
        raise ValueError("Use --crop-size or --crop-height/--crop-width, not both.")
    fallback = args.crop_size if args.crop_size is not None else 640
    args.crop_height = args.crop_height if args.crop_height is not None else (
        fallback if args.crop_size is not None else config.get("input_height", fallback))
    args.crop_width = args.crop_width if args.crop_width is not None else (
        fallback if args.crop_size is not None else config.get("input_width", fallback))
    for value in (args.crop_height, args.crop_width):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("Crop height and width must be positive integers.")
    args.crop_size = (args.crop_height, args.crop_width)
    if args.imgsz is None:
        args.imgsz = args.crop_size
    elif len(args.imgsz) == 1:
        args.imgsz = args.imgsz[0]
    elif len(args.imgsz) == 2:
        args.imgsz = tuple(args.imgsz)
    else:
        raise ValueError("--imgsz accepts one square size or two values: HEIGHT WIDTH.")
    image_sizes = (args.imgsz,) if isinstance(args.imgsz, int) else args.imgsz
    if min(image_sizes) <= 0:
        raise ValueError("--imgsz values must be positive.")
    if args.overlap_percent is not None:
        args.overlap = args.overlap_percent / 100.0
    elif args.overlap is None:
        args.overlap = float(config.get("overlap", 0.2))
    if not 0 <= args.overlap < 1:
        raise ValueError("Overlap must be in [0, 1).")
    if any(round(size * (1 - args.overlap)) <= 0 for size in args.crop_size):
        raise ValueError("Overlap produces a zero-pixel stride on a crop axis.")

