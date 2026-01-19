import numpy as np
import matplotlib.pyplot as plt

'''
This is a simple program that generates a Newton fractal for a user-defined polynomial.

Modifying the polynomial requires a bit of tinkering.
However this program is only used for generating images to be used in my essay, so easy modification tools for other users 
wasn't a primary concern when writing it. It has only been provided mostly as evidence that I did actually generate some of
the images used in my essay by myself.
'''

# colourways
colourways = {
    "cool" : [
        [157, 5, 245],
        [4, 156, 219],
        [4, 214, 176],
        [4, 214, 56],
        [4, 70, 214]
    ],
    "warm" : [
        [242, 237, 216],
        [247, 216, 111],
        [235, 155, 75],
        [212, 77, 23],
        [222, 22, 22]
    ],
    "bright" : [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 0, 255],
        [255, 255, 0]
    ]
}

# polynomial function
def f(z): # polynomial
    return z**5 + z**3 - 1

def df(z): # derivative
    return 5*z**4 + 3*z**2

def build_image(complexPlane, iterationsPlane, rootConvergencePlane, roots, colourways):
    rootColours = np.array(colourways["cool"]) # add multiple colourways together for polynomials of a degree greater than 5
    darkMagnifier = 2 # adjust for the right colouring as depending on the polynomial the image will vary in brightness
    brightness = (iterationsPlane / iterationsPlane.max()**darkMagnifier)

    image = np.zeros(complexPlane.shape + (3,))
    for i in range(len(roots)):
        image[rootConvergencePlane == i] = rootColours[i] * brightness[rootConvergencePlane == i][..., None]

    return image

def main():
    # polynomial attributes
    coeffs = [1, 0, 1, 0, 0, -1]
    roots = np.roots(coeffs)
    maxIterations = 70 # increase if some points havent converged after max iterations
    validApproxThreshold = 1e-9

    # plotting attributes
    scaleResolution = 1000
    uBound = 1 # adjust to "zoom in" or out
    axisRange = np.linspace(-uBound, uBound, scaleResolution)
    x, y = np.meshgrid(axisRange, axisRange)
    z = x + y*1j

    # planes
    complexPlane = z.copy()
    iterationsPlane = np.zeros(z.shape)
    rootConvergencePlane = np.full(z.shape, fill_value=-1)
                                                
    # newton-raphson method
    for i in range(maxIterations):
        z = z - f(z) / df(z)

        for j, root in enumerate(roots):
            mask = (rootConvergencePlane == -1) & (np.abs(z - root) <= validApproxThreshold)
            rootConvergencePlane[mask] = j # root index
            iterationsPlane[mask] = i # iterations completed

    # image
    image = build_image(complexPlane, iterationsPlane, rootConvergencePlane, roots, colourways)
    graphExtent = (-uBound, uBound, -uBound, uBound)

    #plt.style.use("dark_background")
    plt.xlabel("real axis (ℝ)")
    plt.ylabel("imaginary axis (𝕀)")
    plt.title("z^5 + z^3 - 1")
    plt.imshow(image, extent=graphExtent)
    plt.show()

if __name__ == "__main__":
    main()