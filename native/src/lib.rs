//! Optional native scalar interchange and market-local matching kernels.

mod matching;

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyString, PyTuple};

type DecimalWire = (u8, String, i64);

fn exact_tuple<'py>(value: Bound<'py, PyAny>, field: &str) -> PyResult<Bound<'py, PyTuple>> {
    if !value.is_exact_instance_of::<PyTuple>() {
        return Err(PyTypeError::new_err(format!("{field} must be a tuple")));
    }
    Ok(value.downcast_into::<PyTuple>()?)
}

fn exact_int(value: &Bound<'_, PyAny>, field: &str) -> PyResult<()> {
    // Reject bool and numeric subclasses instead of invoking implicit conversion.
    if !value.is_exact_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(format!(
            "{field} must be an exact int"
        )));
    }
    Ok(())
}

fn signed(value: &Bound<'_, PyAny>, field: &str) -> PyResult<i64> {
    exact_int(value, field)?;
    value.extract::<i64>()
}

fn identifier(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    let id = signed(value, "id")?;
    if id < 0 {
        return Err(PyOverflowError::new_err("id must be nonnegative"));
    }
    Ok(id)
}

fn decimal(value: &Bound<'_, PyAny>) -> PyResult<DecimalWire> {
    let parts = exact_tuple(value.clone(), "decimal")?;
    if parts.len() != 3 {
        return Err(PyValueError::new_err("decimal must have three fields"));
    }
    let sign = signed(&parts.get_item(0)?, "decimal sign")?;
    if !(0..=1).contains(&sign) {
        return Err(PyOverflowError::new_err("decimal sign must be 0 or 1"));
    }
    let coefficient = parts.get_item(1)?;
    if !coefficient.is_exact_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "decimal coefficient must be an exact str",
        ));
    }
    let digits: String = coefficient.extract()?;
    if digits.is_empty()
        || !digits.bytes().all(|digit| digit.is_ascii_digit())
        || (digits.len() > 1 && digits.starts_with('0'))
    {
        return Err(PyValueError::new_err("invalid decimal coefficient"));
    }
    let exponent = signed(&parts.get_item(2)?, "decimal exponent")?;
    // Treat coefficients as exact digits, not i64 cents or an f64 approximation.
    Ok((sign as u8, digits, exponent))
}

fn binary64_bits(value: &Bound<'_, PyAny>) -> PyResult<u64> {
    exact_int(value, "binary64 bits")?;
    value.extract::<u64>()
}

fn decode_group<T>(
    group: Bound<'_, PyTuple>,
    decode: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<Option<T>>> {
    group
        .iter()
        .map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                decode(&value).map(Some)
            }
        })
        .collect()
}

#[pyfunction]
fn roundtrip_numeric_v1<'py>(
    py: Python<'py>,
    wire: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyTuple>> {
    let groups = exact_tuple(wire, "numeric batch")?;
    if groups.len() != 4 {
        return Err(PyValueError::new_err("numeric batch must have four groups"));
    }
    // Materialize Rust-owned values first. Do not retain borrowed Python
    // values or reconstruct the response by echoing the original PyObjects.
    let ids = decode_group(exact_tuple(groups.get_item(0)?, "ids")?, identifier)?;
    let integers = decode_group(exact_tuple(groups.get_item(1)?, "integers")?, |value| {
        signed(value, "integer")
    })?;
    let decimals = decode_group(exact_tuple(groups.get_item(2)?, "decimals")?, decimal)?;
    let floats = decode_group(exact_tuple(groups.get_item(3)?, "binary64")?, binary64_bits)?;

    PyTuple::new(
        py,
        [
            PyTuple::new(py, ids)?,
            PyTuple::new(py, integers)?,
            PyTuple::new(py, decimals)?,
            PyTuple::new(py, floats)?,
        ],
    )
}

#[pymodule]
fn daedalus_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("ABI_VERSION", 1)?;
    module.add("NUMERIC_CONTRACT_VERSION", 1)?;
    module.add("MATCHING_CONTRACT_VERSION", 2)?;
    module.add("MATCHING_BATCH_CONTRACT_VERSION", 2)?;
    module.add_class::<matching::NativeBook>()?;
    module.add_function(wrap_pyfunction!(roundtrip_numeric_v1, module)?)?;
    Ok(())
}
