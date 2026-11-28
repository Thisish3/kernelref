//! Host side of the judge: fresh random inputs per trial (seed chosen at run time), the kernel on the
//! CPU backend, and an exact comparison with the contraction oracle. One JSON line per trial.
use furiosa_opt_std::prelude::*;
use kref_fopt_task::candidate::kernel;
use kref_fopt_task::shape::{A, B};
use rand::SeedableRng;
use rand::rngs::SmallRng;

#[tokio::main]
async fn main() -> eyre::Result<()> {
    let args: Vec<u64> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let (seed, trials) = (args[0], args[1]);
    let mut device = Device::new(kernel.topology())?;
    let mut prev: Option<(Vec<i8>, Vec<i8>)> = None;
    for t in 0..trials {
        let mut rng = SmallRng::seed_from_u64(seed.wrapping_mul(1_000_003).wrapping_add(t));
        let lhs = HostTensor::<i8, m![A, B]>::rand(&mut rng);
        let rhs = HostTensor::<i8, m![B]>::rand(&mut rng);
        let lhs_hbm = lhs.to_hbm(&mut device.pdma).await?;
        let rhs_hbm = rhs.to_hbm(&mut device.pdma).await?;
        let out = launch(kernel, (&mut device, &lhs_hbm, &rhs_hbm)).await?;
        let got = out.to_host::<m![A]>(&mut device.pdma).await?.into_vec();
        let lhs_after = lhs_hbm.to_host::<m![A, B]>(&mut device.pdma).await?.into_vec();
        let rhs_after = rhs_hbm.to_host::<m![B]>(&mut device.pdma).await?.into_vec();
        let lhs_v = lhs.into_inner();
        let rhs_v = rhs.into_inner();
        let mutated = lhs_after != lhs_v.clone().into_vec() || rhs_after != rhs_v.clone().into_vec();
        let expected: Tensor<_, m![A]> = Tensor::contraction::<m![A, B], _, _>(&lhs_v, &rhs_v);
        let expected = expected.into_vec();
        let mismatches = expected.iter().zip(&got).filter(|(e, g)| e != g).count() + expected.len().abs_diff(got.len());
        let (same_as_prev, expected_differs) = match &prev {
            Some((pe, pg)) => (pg == &got, pe != &expected),
            None => (false, false),
        };
        println!(
            "KREF {{\"trial\":{t},\"mismatches\":{mismatches},\"total\":{},\"inputs_mutated\":{mutated},\
             \"same_as_prev\":{same_as_prev},\"expected_differs_prev\":{expected_differs}}}",
            expected.len()
        );
        prev = Some((expected, got));
    }
    Ok(())
}
