# Professor's Functions from Classroom
# Functional Data Analysis - B-spline and Fourier Approximation

approx.spline <- function(DATA, order, nknot, Range.grid)
{
	library(splines)
	p <- ncol(DATA)
	nknotmax <- (p - order - 1)%/%2
	if(nknot > nknotmax){
		stop(paste("give a number nknot smaller than ",nknotmax, " for avoiding ill-conditioned matrix"))
	}
	a <- Range.grid[1]
	b <- Range.grid[2]
	Knot <- seq(a, b, length = nknot + 2)[ - c(1, nknot + 2)]
	x <- seq(a, b, length = p)
	Delta <- sort(c(rep(c(a, b), order), Knot))
	BSPLINE <- splineDesign(Delta, x, order)
	CMAT <- crossprod(BSPLINE)
	DMAT <- crossprod(BSPLINE, t(DATA))
	COEF <- symsolve(CMAT, DMAT)
	list(COEF = COEF, APPROX = BSPLINE %*% COEF)
}

symsolve <- function(Asym, Bmat)
{
        n <- ncol(Asym)
        if(max(abs(Asym - t(Asym)))/max(abs(Asym)) > 1e-10)
                stop("Argument not symmetric.")
        Lmat <- chol(Asym, T)
        if(attr(Lmat, "rank") < n)
                stop("Argument singular.")
        Lmatinv <- solve(Lmat[, order(attr(Lmat, "pivot"))])
        Xmat <- Lmatinv %*% t(Lmatinv) %*% Bmat
        return(Xmat)
}
