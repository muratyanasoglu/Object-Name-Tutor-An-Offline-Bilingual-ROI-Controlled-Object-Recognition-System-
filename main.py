try:
    from object_tutor.gui import run
except ModuleNotFoundError:
    import sys, os
    base = getattr(sys, "_MEIPASS", os.path.dirname(__file__))
    sys.path.insert(0, base)
    sys.path.insert(0, os.path.join(base, "object_tutor"))
    from object_tutor.gui import run

if __name__ == "__main__":
    run()