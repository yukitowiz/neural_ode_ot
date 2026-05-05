import copy


def _parse_scalar(value):
    value = value.strip()
    if value in ("true", "True"):
        return True
    if value in ("false", "False"):
        return False
    if value in ("null", "Null", "None", "~"):
        return None
    try:
        if "." in value or "e" in value.lower():
            return float(value)
        return int(value)
    except Exception:
        pass
    if (value.startswith("'") and value.endswith("'")) or (value.startswith('"') and value.endswith('"')):
        return value[1:-1]
    return value


def _simple_yaml_load(text):
    """
    Minimal fallback YAML loader used when PyYAML is unavailable.

    Supported subset:
    - key: value scalars
    - nested dicts by indentation
    - inline lists: [a, b, c]
    - block lists with "- " items
    """
    lines = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        if raw.lstrip().startswith("#"):
            continue
        if "#" in raw:
            raw = raw.split("#", 1)[0].rstrip()
        if raw.strip():
            lines.append(raw.rstrip())
    root = {}
    stack = [(0, root)]

    def current_container(indent):
        while len(stack) > 1 and indent < stack[-1][0]:
            stack.pop()
        return stack[-1][1]

    i = 0
    while i < len(lines):
        line = lines[i]
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        container = current_container(indent)

        if stripped.startswith("- "):
            item = _parse_scalar(stripped[2:])
            if not isinstance(container, list):
                raise ValueError(
                    "Expected list container for block list items but found non-list; "
                    "check YAML indentation and structure."
                )
            container.append(item)
            i += 1
            continue

        if ":" not in stripped:
            i += 1
            continue

        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()

        if val == "":
            j = i + 1
            next_is_list = False
            has_next_content = False
            while j < len(lines):
                nxt = lines[j]
                if not nxt.strip():
                    j += 1
                    continue
                next_indent = len(nxt) - len(nxt.lstrip(" "))
                next_stripped = nxt.strip()
                if next_indent > indent:
                    next_is_list = next_stripped.startswith("- ")
                    has_next_content = True
                break
            
            if has_next_content:
                container[key] = [] if next_is_list else {}
                stack.append((indent + 1, container[key]))
            else:
                container[key] = None
        else:
            if val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                if not inner:
                    container[key] = []
                else:
                    container[key] = [_parse_scalar(x.strip()) for x in inner.split(",")]
            else:
                container[key] = _parse_scalar(val)
        i += 1

    return root


def load_config(path, default_config, yaml_module=None):
    if path is None:
        return copy.deepcopy(default_config)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    if yaml_module is not None:
        cfg = yaml_module.safe_load(raw)
    else:
        cfg = _simple_yaml_load(raw)
    cfg = cfg or {}
    merged = copy.deepcopy(default_config)
    for key, val in cfg.items():
        if isinstance(val, dict) and key in merged and isinstance(merged[key], dict):
            merged[key] = {**merged[key], **val}
        else:
            merged[key] = val
    return merged
