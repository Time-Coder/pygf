"""Graphics math types for Python: vectors, matrices and quaternions on ctypes."""

# `__version__` is the one place the release number is written. pyproject.toml
# reads it from here with `attr`, so the published metadata and this attribute
# cannot disagree -- setuptools parses the literal with an AST reader rather than
# importing the package, which matters because importing it runs the numpy patches
# below (a build machine has no reason to patch its own numpy).
#
# It is a literal rather than an `importlib.metadata` lookup because pygf still
# supports Python 3.7, where `importlib.metadata` does not exist, and because a
# bare source tree that was never installed would otherwise have no version at
# all. A tree that is imported from the repository answers the same number the
# wheel built from it declares.
__version__ = "0.7.1"

from .alias import (
    color3d,
    color3f,
    color3h,
    color4d,
    color4f,
    color4h,
    frame4d,
    normal3d,
    normal3f,
    normal3h,
    point3d,
    point3f,
    point3h,
    texCoord2d,
    texCoord2f,
    texCoord2h,
    texCoord3d,
    texCoord3f,
    texCoord3h,
    vector3d,
    vector3f,
    vector3h,
)
from .bool2 import bool2
from .bool3 import bool3
from .bool4 import bool4
from .double2 import double2
from .double3 import double3
from .double4 import double4
from .float2 import float2
from .float3 import float3
from .float4 import float4
from .funcs import (
    acos,
    acosh,
    all,
    any,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    cbrt,
    ceil,
    clamp,
    conjugate,
    cos,
    cosh,
    cross,
    degrees,
    determinant,
    distance,
    dot,
    dFdx,
    dFdy,
    equal,
    exp,
    exp2,
    expm1,
    exp10,
    fabs,
    faceforward,
    floor,
    fma,
    fmod,
    fract,
    fwidth,
    greaterThan,
    greaterThanEqual,
    hypot,
    inverse,
    isfinite,
    isinf,
    isnan,
    inversesqrt,
    ldexp,
    length,
    lessThan,
    lessThanEqual,
    log,
    log1p,
    log2,
    log10,
    luminance,
    magnitude,
    matrixCompMult,
    max,
    maxcomponent,
    min,
    mincomponent,
    mix,
    mod,
    normalize,
    not_,
    notEqual,
    outerProduct,
    pow,
    radians,
    reflect,
    refract,
    round,
    roundEven,
    saturate,
    sign,
    sin,
    sinh,
    sizeof,
    smoothstep,
    sqrt,
    step,
    tan,
    tanh,
    textureSize,
    trace,
    transformvector,
    transpose,
    trunc,
)
from .genMat import MatType, genMat
from .genMat2 import Mat2Type, genMat2
from .genMat3 import Mat3Type, genMat3
from .genMat4 import Mat4Type, genMat4
from .genQuat import QuatType, genQuat
from .genType import MathForm, genType
from .genVec import VecType, genVec
from .genVec2 import Vec2Type, genVec2
from .genVec3 import Vec3Type, genVec3
from .genVec4 import Vec4Type, genVec4
from .half2 import half2
from .half3 import half3
from .half4 import half4
from .helper import Number, patch_nparray
from .int2 import int2
from .int3 import int3
from .int4 import int4
from .matrix2b import matrix2b
from .matrix2d import matrix2d
from .matrix2f import matrix2f
from .matrix3b import matrix3b
from .matrix3d import matrix3d
from .matrix3f import matrix3f
from .matrix4b import matrix4b
from .matrix4d import matrix4d
from .matrix4f import matrix4f
from .quatb import quatb
from .quatd import quatd
from .quatf import quatf
from .quath import quath
from .uint2 import uint2
from .uint3 import uint3
from .uint4 import uint4

__all__ = [
    "MathForm",
    "genType", "Number",
    "genVec", "VecType",
    "genVec2", "Vec2Type",
    "genVec3", "Vec3Type",
    "genVec4", "Vec4Type",
    "genMat", "MatType",
    "genMat2", "Mat2Type",
    "genMat3", "Mat3Type",
    "genMat4", "Mat4Type",
    "genQuat", "QuatType",
    "bool2", "bool3", "bool4",
    "int2", "int3", "int4",
    "uint2", "uint3", "uint4",
    "half2", "half3", "half4",
    "float2", "float3", "float4",
    "double2", "double3", "double4",
    "vec2", "vec3", "vec4",
    "matrix2b", "matrix3b", "matrix4b",
    "matrix2f", "matrix3f", "matrix4f",
    "matrix2d", "matrix3d", "matrix4d",
    "matrix33", "matrix44",
    "quatb", "quatf", "quatd", "quath",
    "color3h", "color3f", "color3d",
    "color4h", "color4f", "color4d",
    "texCoord2h", "texCoord2f", "texCoord2d",
    "texCoord3h", "texCoord3f", "texCoord3d",
    "normal3h", "normal3f", "normal3d",
    "point3h", "point3f", "point3d",
    "vector3h", "vector3f", "vector3d",
    "frame4d",

    "fabs", "sign", "floor", "ceil", "trunc", "round", "roundEven", "fract", "mod", "fmod",
    "min", "max", "clamp", "mix", "step", "smoothstep", "sqrt", "inversesqrt", "cbrt",
    "pow", "exp", "exp2", "exp10", "log", "log2", "log10", "log1p", "expm1", "ldexp", "fma",
    "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "length", "normalize", "hypot", "distance", "dot", "cross", "faceforward", "reflect", "refract",
    "magnitude", "atan2", "saturate", "degrees", "radians",
    "mincomponent", "maxcomponent", "luminance", "transformvector",
    "transpose", "determinant", "inverse", "trace", "conjugate",
    "matrixCompMult", "outerProduct", "lessThan", "lessThanEqual",
    "greaterThan", "greaterThanEqual", "equal", "notEqual", "any", "all", "not_", "sizeof", "isnan", "isinf", "isfinite",
    "dFdx", "dFdy", "fwidth", "textureSize",
    # The array view and the registry behind it: a sibling package with wider vector types
    # registers them so its arrays get the same element access.
    "VectorArray", "wrap_vector_array", "register_vector_type", "vector_class_for_dtype",
]

# GLSL spelling aliases. These are the same classes under the name a shader
# author expects, so a MaterialX transpiler can map a name without a rename.
vec2 = float2
vec3 = float3
vec4 = float4
matrix33 = matrix3f
matrix44 = matrix4f

patch_nparray()

# The constructors beside numpy.array, so a vector-dtype array is born as the view whose
# elements are vectors (see vector_array). Installing here keeps the whole numpy surface in
# one place: a caller imports pygf and the types behave the same way everywhere.
from .vector_array import (  # noqa: E402  (must follow patch_nparray)
    VectorArray,
    install_vector_array_patches,
    register_vector_type,
    vector_class_for_dtype,
    wrap_vector_array,
)

install_vector_array_patches()
