import jax
import jax.numpy as jnp

@jax.jit
def multiply(a, b): 
  return a * b 

a = jnp.array([1, 2, 3])
b = jnp.array([4, 5, 6])
result = multiply(a, b)
expected = jnp.array([4, 10, 18])
assert bool(jnp.array_equal(result, expected))
print("JAX JIT computation passed:",result)
print("Available JAX devices:", jax.devices())
