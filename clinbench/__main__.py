import faulthandler

from .cli import main

# a native crash (exit 139) then prints the Python stack, file and line only
faulthandler.enable()
main()
